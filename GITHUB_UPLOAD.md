# Upload this project to GitHub

1. Extract this ZIP.
2. Open the extracted `real-estate-price-prediction` folder.
3. Create a new empty GitHub repository named `real-estate-price-prediction`.
4. In a terminal opened at this folder, run:

```bash
git init
git add .
git commit -m "Add real estate price prediction project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/real-estate-price-prediction.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

Before submitting, add your own details to README and follow the internship's
AI-assistance disclosure rules. Do not claim independent authorship of code
you have not independently written or understood.

The repository contains source code and instructions, not invented performance
claims. The training script downloads the public California Housing dataset
on its first run and writes metrics and a model artifact locally.
