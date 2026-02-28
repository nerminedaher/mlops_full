# TODO List - Fix Problems (COMPLETED)

## Problems Identified and Fixed:

### 1. PostgreSQL Database Initialization Issue
- **Issue**: The init_db.sql tried to CREATE DATABASE but PostgreSQL by default only creates the database specified in POSTGRES_DB
- **Fix**: Modified init_db.sql to connect to the 'mlops' database first, then create the other databases
- **File**: scripts/init_db.sql

### 2. MinIO Healthcheck Issue  
- **Issue**: Healthcheck used `mc ready local` but mc is not installed in MinIO container
- **Fix**: Created custom MinIO Dockerfile with curl installed for HTTP healthcheck
- **File**: docker/minio/Dockerfile (new)
- **Changes**: docker-compose.yml now builds custom MinIO image with curl support

## Summary of Changes:
1. scripts/init_db.sql - Fixed database creation logic
2. docker/minio/Dockerfile - Created custom MinIO image with curl
3. docker-compose.yml - Updated to use custom MinIO build
