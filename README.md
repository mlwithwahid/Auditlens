# AuditLens

AuditLens profiles and deterministically cleans uploaded CSV/XLSX data, runs analyst code in the Docker sandbox, then independently verifies each figure with DuckDB SQL.

## Run locally on Windows

Docker Desktop must be running; the sandbox image is built automatically on first use.
The new pinned packages are `streamlit==1.68.0`, `python-multipart==0.0.37`, and
`httpx==0.29.0`; install the requirements once from the repository root:

```powershell
python -m pip install -r requirements.txt
```

In the first PowerShell terminal, from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell terminal, also from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
$env:AUDITLENS_API_URL = "http://127.0.0.1:8000"
python -m streamlit run apps/ui/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open the local Streamlit address printed in the second terminal. The API accepts uploads only on loopback; uploaded files and their history are removed after 24 hours.
