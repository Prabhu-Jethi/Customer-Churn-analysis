import { Analytics } from "@vercel/analytics/next";
import localFont from "next/font/local";
import "./globals.css";

const dmSans = localFont({
  src: "./fonts/dm-sans-latin.woff2",
  weight: "400 700",
  style: "normal",
  variable: "--font-dm-sans",
  display: "swap",
});

const manrope = localFont({
  src: "./fonts/manrope-latin.woff2",
  weight: "500 800",
  style: "normal",
  variable: "--font-manrope",
  display: "swap",
});

export const metadata = {
  title: "ChurnIQ — Customer Retention Intelligence",
  description:
    "Customer churn prediction, explainability and retention intelligence.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" className={`${dmSans.variable} ${manrope.variable}`}>
      <body>{children} <Analytics /></body>
    </html>
  );
}
