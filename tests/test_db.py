"""Test PostgreSQL connectivity for the application database."""

from sqlalchemy import text
from app.database.database import engine

try:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT current_database(), current_user"))

        print(result.fetchone())
        print("PostgreSQL connected successfully!")

except Exception as e:
    print(f"Database connection failed: {e}")

finally:
    engine.dispose()
