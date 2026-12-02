import type { Metadata, Viewport } from "next";

import { DemoStrip } from "@/components/DemoStrip";
import { Shell } from "@/components/Shell";

import "./globals.css";

const DESCRIPTION =
  "A replay of one recorded argus-proof run: a LoRA trained for 1600 steps, every checkpoint scored on identity, prompt match and quality, and where it peaks.";
const OG_IMAGE = {
  url: "/og.png",
  width: 1200,
  height: 630,
  alt: "Argus Proof in dark mode: the same eight prompts in three rows, held-out reference photos of a red-haired woman on top, a no-LoRA row of generic dark-haired women below, then the step-320 row marked ship this, where she reappears; each generated tile shows its verdict mark and identity score",
};

export const metadata: Metadata = {
  metadataBase: new URL("https://proof.dragonhound.dev"),
  title: { default: "Argus Proof demo · Dragonhound Labs", template: "%s · Argus Proof demo" },
  description: DESCRIPTION,
  // Favicons: argus-cortex brand/packages/proof/favicon/, copied unchanged (all rights reserved). favicon.ico,
  // icon.svg and apple-icon.png sit in src/app/ and Next emits their tags; icon-192/512 in public/ are for the
  // manifest. The header mark is public/brand/argus-proof-{light,dark}.svg from brand/packages/proof/, unchanged.
  manifest: "/site.webmanifest",
  // One URL for search engines: without it, variants such as /?utm_source=... read as duplicates (#166).
  alternates: { canonical: "/" },
  // The share card: public/og.png (1200x630). Relative URLs resolve against metadataBase. The demo is one page, so the
  // layout's tags are the page's.
  openGraph: {
    type: "website",
    siteName: "Dragonhound Labs",
    title: "Argus Proof demo",
    description: DESCRIPTION,
    url: "/",
    images: [OG_IMAGE],
  },
  twitter: {
    card: "summary_large_image",
    title: "Argus Proof demo",
    description: DESCRIPTION,
    images: [{ url: OG_IMAGE.url, alt: OG_IMAGE.alt }],
  },
};

// The browser chrome follows the page: the family's --dh-bg values (a <meta> can't read a CSS variable).
export const viewport: Viewport = {
  colorScheme: "light dark",
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#fbfbf9" },
    { media: "(prefers-color-scheme: dark)", color: "#121416" },
  ],
};

// The family theme script (public/dh-theme.js) is added by scripts/csp.mjs, blocking and first in <head> after the
// Trusted Types policy, so the saved choice is on <html> before the first paint.
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning data-dh-site="proof">
      <body className="min-h-dvh">
        <a href="#main" className="skip-link">
          Skip to content
        </a>
        <DemoStrip />
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}
