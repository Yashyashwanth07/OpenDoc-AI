# Deployment

## Streamlit Community Cloud

1. Publish the repository to GitHub as a public repository. Keep the project source available and expose the source URL from the deployed app.
2. Sign in to Streamlit Community Cloud. Select **Create app**, then choose deployment from GitHub.
3. Enter your repository, branch and `app.py` as the main file path.
4. Under **Advanced settings**, choose Python 3.12. Add `OPENDOC_SOURCE_URL = "https://github.com/OWNER/OpenDoc-AI"` in the Secrets text area. Add `GROQ_API_KEY = "your-free-organization-key"` if using a shared host key. Offline excerpts and user-provided keys work without a host key.
5. Save and deploy. The build installs `requirements.txt` and the Tesseract packages in `packages.txt`.
6. Load the sample documents, issue a question and open its citations. Check the Evaluation tab using a checked-in benchmark export. Try a scanned PNG and verify that it returns a page citation. With a key configured, test a hosted answer.
7. Review Community Cloud logs and resource usage. If memory is tight, set `OPENDOC_RERANK = "false"` in Secrets and reboot. The embedding model is loaded at first indexing. Sleeping/short-lived app processes can cause cold starts or clear sessions.

[Streamlit deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Streamlit Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## Hugging Face Docker Space

Hugging Face lists CPU Basic compute at zero hourly cost and requires a paid plan to create Docker Spaces. This option applies to an account with existing Docker Space eligibility. Use Community Cloud if a paid subscription is out of scope. [Spaces account and hardware terms](https://huggingface.co/docs/hub/spaces-overview)

1. If eligible, create a public **Docker** Space with **CPU Basic** hardware.
2. Copy this repository into the Space repository. Prepend this YAML header to the Space's root README and keep the Dockerfile at the repository root.
3. In the Space settings add the optional key as a secret and the GitHub source URL as a variable. Push the files to the Space's `main` branch.
4. Wait for the container build and open the Space app. The Dockerfile listens on port 7860 as a non-root user.

```yaml
---
title: OpenDoc AI
sdk: docker
app_port: 7860
---
```

For local Docker, use `docker build -t opendoc-ai .` and `docker run --rm -p 7860:7860 opendoc-ai`. Pass a secret using `--env-file .env` before the image name when needed. Visit `http://localhost:7860`.

