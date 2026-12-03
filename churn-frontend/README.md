# ChurnIQ Frontend

Next.js 16 (App Router) interactive web interface for **ChurnIQ**, connected directly to the FastAPI Random Forest + SHAP backend.

## Features

- Responsive dark-mode SaaS workspace with `next/font/local` (`DM Sans` + `Manrope` `.woff2`) and `@vercel/analytics`
- Interactive customer risk controls (`tenure`, `MonthlyCharges`, `Contract`, `InternetService`, `TechSupport`, `OnlineSecurity`, `PaymentMethod`) plus one-click persona presets
- Semantic color-coded risk states aligned with the FastAPI backend:
  - **Low (`< 25%`):** Green
  - **Medium (`25% – 49.9%`):** Amber
  - **High (`>= 50%`):** Red
- Real-time SHAP Top-5 attribution visualization (distinguishing risk-increasing vs risk-reducing drivers)
- Prioritized retention recommendation modal, live `/analytics` contract churn breakdown, inline API error banner with retry, and session prediction history

## Local Development

1. Configure `.env.local` (see `.env.example`):

   ```env
   NEXT_PUBLIC_API_URL=http://localhost:8000
   ```

2. Install dependencies and start the Next.js dev server:

   ```bash
   npm install
   npm run dev
   ```

3. Open `http://localhost:3000`.
