import os
import numpy as np
from vault import Vault, VECTOR_SIZE


def connect(autocommit=True):
    import mysql.connector

    return mysql.connector.connect(
        host="127.0.0.1",
        user=os.environ["SG_USER"],
        password=os.environ["SG_PASSWORD"],
        database=os.getenv("SG_DATABASE", "studyguard"),
        autocommit=autocommit,
    )


class Roster:
    def __init__(self, db, vault):
        self.db = db
        self.vault = vault

    def query(self, sql, args=()):
        with self.db.cursor() as cursor:
            cursor.execute(sql, args)
            return cursor.fetchall() if cursor.with_rows else cursor.lastrowid

    def enroll(self, sid, name, vector):
        record = self.vault.seal(sid, name, vector)
        self.query(
            "INSERT INTO students(id,name,embedding) VALUES(%s,%s,%s)",
            (sid, "[protected]", record),
        )

    def students(self, exam):
        rows = self.query(
            "SELECT s.id,s.embedding,a.seen FROM students s JOIN assignments a ON s.id=a.student_id WHERE a.exam_id=%s",
            (exam,),
        )
        for sid, record, seen in rows:
            name, vector = self.vault.read(sid, record)
            yield sid, name, seen, np.frombuffer(vector, dtype="<f4")

    def migrate(self):
        if self.db.autocommit:
            raise ValueError("Migration requires a transaction")
        rows = self.query("SELECT id,name,embedding FROM students FOR UPDATE")
        for sid, name, data in rows:
            if len(data) == VECTOR_SIZE and name != "[protected]":
                record = self.vault.seal(sid, name, data)
                self.query(
                    "UPDATE students SET name=%s,embedding=%s WHERE id=%s",
                    ("[protected]", record, sid),
                )
            else:
                self.vault.read(sid, data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Protect legacy enrollment data after backing up MySQL."
    )
    parser.add_argument("--migrate", required=True, action="store_true")
    parser.parse_args()
    vault = Vault.configured()
    with connect(False) as db:
        try:
            Roster(db, vault).migrate()
            db.commit()
        except Exception:
            db.rollback()
            raise
