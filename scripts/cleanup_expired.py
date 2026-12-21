from app.services.retention import cleanup_expired_records

if __name__ == "__main__":
    print(f"Expired requests deleted: {cleanup_expired_records()}")
