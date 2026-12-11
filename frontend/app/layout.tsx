import type { Metadata } from "next";
import { Readex_Pro } from "next/font/google";
import Topbar from "@/components/Topbar";
import { TwinProvider } from "@/lib/TwinContext";
import "./globals.css";

// One family for Latin and Arabic, so captions in either language look the same.
const readex = Readex_Pro({ subsets: ["latin", "arabic"], weight: ["300", "400", "500", "600"], variable: "--font-readex", display: "swap" });

export const metadata: Metadata = {
  title: "Class Twin",
  description: "Live console for the Class Twin: captions, drafts and controls for a meeting.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={readex.variable} suppressHydrationWarning>
      <body suppressHydrationWarning>
        <TwinProvider>
          <Topbar />
          {children}
        </TwinProvider>
      </body>
    </html>
  );
}
