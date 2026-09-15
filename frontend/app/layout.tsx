import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DrugMicrobeAI — Research Interface",
  description:
    "Research interface for drug–microbe interaction prediction using heterogeneous graph neural networks.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
