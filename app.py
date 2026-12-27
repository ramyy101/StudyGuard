"""StudyGuard desktop console. Camera frames stay in memory."""

import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import cv2
from roster import Roster, connect
from vault import Vault
from PIL import Image, ImageTk
from vision import Vision


class Console:
    def __init__(self, root):
        self.root = root
        root.title("StudyGuard | Exam room")
        root.geometry("1150x750")
        vault = Vault.configured()
        self.db = connect()
        self.records = Roster(self.db, vault)
        self.query = self.records.query
        self.model = None
        self.messages = queue.Queue(maxsize=2)
        self.stop = threading.Event()
        self.worker = None
        self.active = None
        self.selection = tk.StringVar()
        self.status = tk.StringVar(
            value="Choose an exam and assign students before starting."
        )
        toolbar = ttk.Frame(root, padding=10)
        toolbar.pack(fill="x")
        self.exam = ttk.Combobox(
            toolbar, textvariable=self.selection, state="readonly", width=34
        )
        self.exam.pack(side="left")
        self.exam.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        self.tools = []
        for title, method in [
            ("Hall", self.hall),
            ("Exam", self.add_exam),
            ("Student", self.student),
            ("Assign", self.assign),
            ("Start", self.start),
            ("Stop", self.stop.set),
            ("Refresh", self.refresh),
        ]:
            button = ttk.Button(
                toolbar, text=title, command=lambda f=method: self.guard(f)
            )
            button.pack(side="left", padx=3)
            if title not in ("Stop", "Refresh"):
                self.tools.append(button)
        top = ttk.Frame(root, padding=10)
        top.pack(fill="both", expand=True)
        self.camera = ttk.Label(top, text="Camera off", anchor="center")
        self.camera.pack(side="left", fill="both", expand=True)
        self.roster = self.grid(top, ["ID", "Student", "First seen"], 12)
        self.flags = self.grid(
            root, ["ID", "Student ID", "Time", "Observation", "Review"], 7
        )
        foot = ttk.Frame(root, padding=10)
        foot.pack(fill="x")
        ttk.Label(foot, textvariable=self.status).pack(side="left")
        for state in ("Dismissed", "Reviewed", "Pending"):
            ttk.Button(
                foot,
                text=state,
                command=lambda s=state: self.guard(lambda: self.review(s)),
            ).pack(side="right")
        self.reload_exams()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(60, self.poll)

    def grid(self, parent, columns, height):
        table = ttk.Treeview(
            parent, columns=columns, show="headings", height=height, selectmode="browse"
        )
        for col in columns:
            table.heading(col, text=col)
            table.column(col, width=65 if col == "ID" else 160)
        table.pack(fill="both", expand=True)
        return table

    def guard(self, operation):
        try:
            operation()
        except ValueError as exc:
            messagebox.showerror("StudyGuard", str(exc))
        except Exception:
            messagebox.showerror(
                "StudyGuard", "Operation failed. Check database access and input."
            )

    def exam_id(self):
        if not self.selection.get():
            raise ValueError("Register a hall and exam first.")
        return int(self.selection.get().split(" | ")[0])

    def reload_exams(self):
        rows = self.query(
            "SELECT e.id,e.title,h.name FROM exams e JOIN halls h ON h.id=e.hall_id ORDER BY e.id DESC"
        )
        self.exam["values"] = [" | ".join(map(str, r)) for r in rows]
        if rows:
            self.exam.current(0)
            self.refresh()

    def refresh(self):
        if not self.selection.get():
            return
        eid = self.exam_id()
        roster = [
            (sid, name, seen) for sid, name, seen, _ in self.records.students(eid)
        ]
        flags = self.query(
            "SELECT id,student_id,at_time,kind,review FROM flags WHERE exam_id=%s ORDER BY id DESC",
            (eid,),
        )
        for table, rows in ((self.roster, roster), (self.flags, flags)):
            table.delete(*table.get_children())
            for r in rows:
                table.insert(
                    "", "end", values=["—" if v is None else str(v) for v in r]
                )
        count = sum(r[-1] is not None for r in roster)
        self.status.set(
            f'Attendance {count}/{len(roster)}    •    {len(flags)} observations    •    {sum(r[-1]=="Pending" for r in flags)} pending review'
        )

    def ask(self, text):
        return (
            simpledialog.askstring("StudyGuard", text, parent=self.root) or ""
        ).strip()

    def hall(self):
        name = self.ask("Hall name")
        if name:
            key = self.query("INSERT INTO halls(name) VALUES(%s)", (name,))
            self.status.set(f"Hall ID {key}")

    def add_exam(self):
        halls = self.query("SELECT id,name FROM halls ORDER BY id")
        if not halls:
            raise ValueError("Create a hall first.")
        key = self.ask("Hall ID\n" + "\n".join(f"{i}   {n}" for i, n in halls))
        if not key:
            return
        title = self.ask("Exam title")
        if title:
            self.query(
                "INSERT INTO exams(title,hall_id) VALUES(%s,%s)", (title, int(key))
            )
            self.reload_exams()

    def load(self):
        if self.model is None:
            self.model = Vision(os.getenv("SG_WEIGHTS", "weights"))
        return self.model

    def student(self):
        sid = self.ask("Student ID")
        if not sid:
            return
        name = self.ask("Student name")
        if not name:
            return
        path = filedialog.askopenfilename(title="Select an authorized enrollment photo")
        if path:
            embedding = self.load().enroll(cv2.imread(path))
            self.records.enroll(sid, name, embedding)
            self.status.set(f"Registered {sid}. Assign this ID to an exam.")

    def assign(self):
        eid = self.exam_id()
        sid = self.ask("Registered student ID")
        if sid:
            self.query(
                "INSERT INTO assignments(exam_id,student_id) VALUES(%s,%s)", (eid, sid)
            )
            self.refresh()

    def review(self, state):
        selected = self.flags.selection()
        if not selected:
            raise ValueError("Select an observation.")
        fid = self.flags.item(selected[0], "values")[0]
        self.query(
            "UPDATE flags SET review=%s WHERE id=%s AND exam_id=%s",
            (state, fid, self.exam_id()),
        )
        self.refresh()

    def start(self):
        if self.worker is not None:
            return
        eid = self.exam_id()
        roster = {sid: vector for sid, _, _, vector in self.records.students(eid)}
        if not roster:
            raise ValueError("Assign students first.")
        self.load().reset()
        self.active = eid
        self.seen = set()
        self.stop.clear()
        self.exam.configure(state="disabled")
        for tool in self.tools:
            tool.configure(state="disabled")
        self.worker = threading.Thread(target=self.capture, args=(roster,), daemon=True)
        self.worker.start()

    def capture(self, roster):
        camera = None
        try:
            camera = cv2.VideoCapture(int(os.getenv("SG_CAMERA", "0")))
            counts = {}
            while not self.stop.is_set():
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera unavailable")
                present, flags = self.model.scan(frame, roster)
                counts = {s: counts.get(s, 0) + 1 for s in present}
                stable = {s for s, n in counts.items() if n >= 3}
                self.messages.put(("frame", frame, stable, flags))
        except Exception as exc:
            self.messages.put(("error", "Check the camera and model files."))
        finally:
            if camera is not None:
                camera.release()
            self.messages.put(("end",))

    def process(self, event):
        if event[0] == "error":
            messagebox.showerror("Camera", event[1])
        elif event[0] == "end":
            self.worker = None
            self.camera.configure(image="", text="Camera off")
            self.camera.image = None
            self.exam.configure(state="readonly")
            for tool in self.tools:
                tool.configure(state="normal")
        else:
            _, frame, stable, signals = event
            changed = False
            for sid in stable - self.seen:
                self.query(
                    "UPDATE assignments SET seen=COALESCE(seen,NOW()) WHERE exam_id=%s AND student_id=%s",
                    (self.active, sid),
                )
                self.seen.add(sid)
                changed = True
            for sid, kind in signals:
                if sid in stable:
                    self.query(
                        "INSERT INTO flags(exam_id,student_id,kind) VALUES(%s,%s,%s)",
                        (self.active, sid, kind),
                    )
                    changed = True
            if changed:
                self.refresh()
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.thumbnail((640, 400))
            self.camera.image = ImageTk.PhotoImage(image)
            self.camera.configure(image=self.camera.image, text="")

    def poll(self):
        try:
            self.process(self.messages.get_nowait())
        except queue.Empty:
            pass
        except Exception as exc:
            self.stop.set()
            self.status.set("Session stopped. Check camera and database access.")
        self.root.after(60, self.poll)

    def close(self):
        self.stop.set()
        self.db.close()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Console(window)
    window.mainloop()
