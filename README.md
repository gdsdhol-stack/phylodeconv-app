# phylodeconv Web App (Streamlit Community Cloud)

Always-free ($0) Streamlit wrapper for [`gdsdhol-stack/phylodeconv`](https://github.com/gdsdhol-stack/phylodeconv).

## Deploy Free in 3 Steps

1. Create a **public** GitHub repo named `phylodeconv-app` under `gdsdhol-stack` and push the contents of this folder:
   ```bash
   git init -b main
   git add .
   git commit -m "Initial Streamlit wrapper for phylodeconv"
   git remote add origin https://github.com/gdsdhol-stack/phylodeconv-app.git
   git push -u origin main
   ```
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app** → pick `gdsdhol-stack/phylodeconv-app`, branch `main`, main file `app.py` → **Deploy**.
3. Copy your live `https://*.streamlit.app` URL into `launchUrl:` inside `website/src/content/pipelines/phylodeconv.md` and push `gdsdhol-stack.github.io`!

> Note: Free Streamlit Community Cloud apps sleep after 12 hours of inactivity and wake when a visitor clicks the wake-up button.
