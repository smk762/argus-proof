import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "Not found" };

// Next's built-in 404 styles itself with inline style attributes and a <style> block, which the page's CSP
// (style-src 'self') blocks, so it rendered unstyled. This one uses the site's own stylesheet.
export default function NotFound() {
  return (
    <section className="max-w-3xl py-16" aria-labelledby="not-found">
      <p className="mb-2 font-mono text-small font-semibold text-text-muted">404</p>
      <h1 id="not-found" className="mb-3 font-display text-heading font-semibold text-text-primary">
        There is no page here.
      </h1>
      <p className="text-body text-text-secondary">
        The demo is one page.{" "}
        <Link href="/" className="text-interactive underline">
          Back to the Argus Proof demo
        </Link>
        .
      </p>
    </section>
  );
}
