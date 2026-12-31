# Azure App Service deployment

This repository is configured to serve the static frontend and FastAPI backend
from one Linux App Service. The browser calls `/api/...` on the same origin;
no localhost URL or separate frontend host is required.

## Recommended Azure configuration

- App Service: Linux, Python 3.12, Basic B1.
- Deployment source: GitHub (the repository's `main` branch).
- Startup command: `bash startup.sh`
- App setting: `WEBSITES_ENABLE_APP_SERVICE_STORAGE=true`
- App setting (optional): `APP_STORAGE_DIR=/home/data/analyses`
- App setting (optional): `CORS_ALLOWED_ORIGINS=https://your-other-frontend.example`
  Leave unset when frontend and API use the same App Service domain.

The B1 plan is CPU-only and has limited memory. Keep one Uvicorn worker initially.
The image pipeline is CPU-intensive; test with representative images and avoid
running multiple analyses concurrently. A single analysis can take noticeably
longer than a normal API request.

## GitHub deployment

1. Push this repository to GitHub (do not commit datasets, uploads, `.venv`,
   generated `outputs/`, or secrets).
2. In Azure Portal, create a Linux Web App using Python 3.12 and the B1 plan.
3. In Deployment Center, connect the GitHub repository and `main` branch.
4. Set the startup command and app settings listed above.
5. Deploy, then check `https://<app-name>.azurewebsites.net/api/health`.
6. Open `https://<app-name>.azurewebsites.net/` for the website.

If Azure's build process does not install both dependency files automatically,
configure the deployment build command to run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r backend/requirements.txt
```

## Storage and dataset behavior

Analysis files are written under `/home/data/analyses` on Azure. This requires
App Service persistent storage to be enabled. This is suitable for a first
single-instance deployment, but it is not a replacement for Azure Blob Storage
if the app later scales out or needs durable managed object storage.

The COCO-FreeView dataset and its manifest are intentionally not included in
the repository. Therefore arbitrary uploads will not show a recorded-human-
fixation overlay. The image-only feature and virtual-scanpath pipeline remains
available.

## Operational notes

- The upload endpoint accepts PNG/JPEG only, with a 10 MB file limit and a
  25-megapixel image limit.
- The app currently has no user authentication or per-user quota. Do not treat
  uploaded images as private or deploy this as a multi-user production service
  until access control, retention cleanup, and abuse/rate controls are added.
- Keep one worker on B1 to limit memory pressure. Do not increase workers until
  memory and concurrent-analysis behavior have been load-tested.
- Use Azure Application Insights / Log stream to inspect runtime errors.
