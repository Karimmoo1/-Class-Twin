import type { Metadata } from "next";
import { IBM_Plex_Sans, IBM_Plex_Sans_Arabic } from "next/font/google";
import Sidebar from "@/components/Sidebar";
import { TwinProvider } from "@/lib/TwinContext";
import "./globals.css";

// Same type as DistriMind. The fonts are downloaded at build time and served from this app.
const plex = IBM_Plex_Sans({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-plex", display: "swap" });
const plexArabic = IBM_Plex_Sans_Arabic({ subsets: ["arabic"], weight: ["400", "500", "600"], variable: "--font-plex-arabic", display: "swap" });

export const metadata: Metadata = {
  title: "Class Twin",
  description: "Live console for the Class Twin: captions, drafts and controls for a meeting.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${plex.variable} ${plexArabic.variable}`} suppressHydrationWarning>
      <body suppressHydrationWarning>
        <TwinProvider>
          <div className="app">
            <Sidebar />
            <div className="app-content">{children}</div>
          </div>
        </TwinProvider>
      </body>
    </html>
  );
}
