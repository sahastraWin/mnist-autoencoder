"use client";

import { Code, SunMoon } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";

import { Button, buttonVariants } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const PAGES = [
  ["/", "Map"],
  ["/repair", "Repair"],
  ["/blend", "Blend"],
  ["/new", "Invent"],
  ["/compare", "Compare"],
  ["/train", "Train"],
] as const;

export const SOURCE = "https://github.com/sahastraWin/mnist-autoencoder";

export function SiteHeader() {
  const path = usePathname();
  const { resolvedTheme, setTheme } = useTheme();
  return (
    <header className="bg-card border-b">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 px-4 sm:px-6">
        <Link
          href="/"
          className="focus-visible:ring-ring/50 flex h-12 items-center gap-2 text-base font-semibold outline-none focus-visible:ring-3"
        >
          {/* The loupe from the map */}
          <span className="border-mask bg-film size-4 rounded-full border-[3px]" aria-hidden />
          mnist-autoencoder
        </Link>
        <nav
          className="order-last -mx-2 flex w-[calc(100%+1rem)] justify-between md:order-none md:mx-0 md:w-auto md:justify-start"
          aria-label="Pages"
        >
          {PAGES.map(([href, label]) => (
            <Link
              key={href}
              href={href}
              aria-current={path === href ? "page" : undefined}
              className={cn(
                "focus-visible:ring-ring/50 flex h-11 shrink-0 items-center border-b-2 border-transparent px-2.5 font-medium sm:px-3 outline-none focus-visible:ring-3 sm:h-12",
                path === href ? "border-mask" : "text-muted-foreground hover:text-foreground",
              )}
            >
              {label}
            </Link>
          ))}
        </nav>
        <a
          href={SOURCE}
          target="_blank"
          rel="noreferrer"
          className={cn(buttonVariants({ variant: "ghost" }), "ml-auto h-10 gap-1.5 px-2.5")}
        >
          <Code /> Source
        </a>
        <Button
          variant="ghost"
          className="size-10"
          aria-label="Switch between light and dark"
          onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
        >
          <SunMoon />
        </Button>
      </div>
    </header>
  );
}
