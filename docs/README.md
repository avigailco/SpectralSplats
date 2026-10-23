# Project website

This directory contains the SpectralSplats project website. The research code,
installation instructions, and main README live at the repository root.

```text
docs/
├── index.html     # Project page
├── static/        # Images, videos, PDFs, and other website assets
└── .nojekyll      # Serve the static files without Jekyll processing
```

## GitHub Pages configuration

After uploading this layout, open the repository's **Settings → Pages** and set:

- Source: **Deploy from a branch**
- Branch: **master** (or the default branch if renamed)
- Folder: **/docs**

Click **Save**. The website URL remains
<https://avigailco.github.io/SpectralSplats/>; `/docs` is the publishing source
directory and is not added to the public URL.

The repository-root `index.html` redirects to `docs/` as a compatibility fallback
for the existing root-based publishing configuration. The root `.nojekyll` file
keeps that fallback deployment static. Once Pages publishes from `/docs`, those
root compatibility files are outside the published directory.

Keep `static/` inside this directory so the relative asset paths in `index.html`
continue to work. `static/sc4d/` contains website media; the uppercase `SC4D/`
directory at the repository root contains a required code dependency.

## Local preview

From the repository root, run:

```bash
python -m http.server 8000 --directory docs
```

Then open <http://localhost:8000/>.

GitHub documents publishing from `/docs` here:
<https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site>.
