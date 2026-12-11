import type { Metadata } from "next";
import type { ReactNode } from "react";

import "./globals.css";
import { EB_Garamond, Geist, JetBrains_Mono } from "next/font/google";
import { cn } from "@/lib/utils";

const geist = Geist({ subsets: ["latin"], variable: "--font-sans" });
const garamond = EB_Garamond({ subsets: ["latin"], variable: "--font-display", weight: ["400", "500", "600", "700"] });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono", weight: ["400", "500"] });

export const metadata: Metadata = {
  title: "Policy Q&A",
  description:
    "Ask questions about company policies with citations. Grounded answers from the Meridian Labs sample corpus.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={cn("font-sans", geist.variable, garamond.variable, mono.variable)}>
      <body>{children}</body>
    </html>
  );
}
