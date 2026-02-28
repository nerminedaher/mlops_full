-- Connect to the default mlops database to create other databases
\c mlops;

-- Drop and recreate databases if they exist (for clean setup)
DROP DATABASE IF EXISTS mlflow;
DROP DATABASE IF EXISTS zenml;

-- Create databases for MLflow and ZenML
CREATE DATABASE mlflow;
CREATE DATABASE zenml;

-- Grant privileges
GRANT ALL PRIVILEGES ON DATABASE mlflow TO admin;
GRANT ALL PRIVILEGES ON DATABASE zenml TO admin;

-- Connect to mlflow and grant
\c mlflow;
GRANT ALL ON SCHEMA public TO admin;

-- Connect to zenml and grant
\c zenml;
GRANT ALL ON SCHEMA public TO admin;
