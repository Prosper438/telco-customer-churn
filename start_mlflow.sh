#!/usr/bin/env bash
WIN_IP=$(ip route show | grep -i default | awk '{ print $3 }')
mlflow server \
  --backend-store-uri "mssql+pymssql://prosperamedu:winningfaith@$WIN_IP:1433/churn_database" \
  --default-artifact-root ./mlartifacts \
  --port 5002
