import "@fontsource/barlow/400.css";
import "@fontsource/barlow/500.css";
import "@fontsource/barlow/600.css";
import "@fontsource/barlow-condensed/500.css";
import "@fontsource/barlow-condensed/600.css";
import "./globals.css";

import type { Metadata } from "next";
import { ThemeProvider } from "next-themes";

import { SiteHeader } from "@/components/site-header";
import { Toaster } from "@/components/ui/sonner";

export const metadata: Metadata = {
  title: "mnist-autoencoder",
  description: "What autoencoders keep of a picture, what they repair, and what they make up.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="flex min-h-dvh flex-col">
        <ThemeProvider
          attribute="class"
          defaultTheme="system"
          enableSystem
          disableTransitionOnChange
        >
          <a
            href="#content"
            className="bg-foreground text-background sr-only z-50 rounded-md px-4 py-2 font-medium focus:not-sr-only focus:absolute focus:top-2 focus:left-2"
          >
            Skip to the content
          </a>
          <SiteHeader />
          <main id="content" className="mx-auto w-full max-w-7xl flex-1 px-4 py-5 sm:px-6">
            {children}
          </main>
          <footer className="text-muted-foreground mx-auto mt-6 w-full max-w-7xl px-4 pb-6 sm:px-6">
            <p className="border-t pt-4">
              Three autoencoders, with layers, losses and Adam built from scratch on TensorFlow,
              without Keras. The decoder on the map runs in your browser.
            </p>
          </footer>
          <Toaster position="top-center" />
        </ThemeProvider>
      </body>
    </html>
  );
}
