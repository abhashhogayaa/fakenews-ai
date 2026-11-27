import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Explainable Fake News & Deepfake Detection",
  description: "Multimodal, explainable misinformation detection dashboard",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
