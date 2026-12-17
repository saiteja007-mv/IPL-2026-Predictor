import type { Metadata } from "next";
import {
  Archivo,
  Atkinson_Hyperlegible,
  Big_Shoulders,
} from "next/font/google";
import { AccountControl } from "@/auth/AccountControl";
import { AuthProvider } from "@/auth/AuthProvider";
import { MainNav } from "@/components/main-nav";
import { TooltipProvider } from "@/components/ui/tooltip";
import "./globals.css";

const display = Big_Shoulders({
  variable: "--font-big-shoulders",
  subsets: ["latin"],
  axes: ["opsz"],
});

const archivo = Archivo({
  variable: "--font-archivo",
  subsets: ["latin"],
});

const body = Atkinson_Hyperlegible({
  variable: "--font-body",
  subsets: ["latin"],
  weight: ["400", "700"],
});

export const metadata: Metadata = {
  title: "IPL 2026 Match Predictor",
  description: "Predict IPL match winners with an ML model trained on 18 seasons.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${display.variable} ${archivo.variable} ${body.variable}`}
    >
      <body>
        <a href="#main" className="skip-link">
          Skip to content
        </a>
        <AuthProvider>
          <header className="site-header">
            <MainNav />
            <AccountControl />
          </header>
          <TooltipProvider>
            <main id="main" className="site-main">
              {children}
            </main>
          </TooltipProvider>
        </AuthProvider>
      </body>
    </html>
  );
}
