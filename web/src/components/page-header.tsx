"use client";

import { useEffect } from "react";

/** The heading of a page, what the page is for, and its main control on the right. */
export function PageHeader({
  title,
  tab,
  children,
  action,
}: {
  title: React.ReactNode;
  /** What the browser tab says. */
  tab: string;
  children?: React.ReactNode;
  action?: React.ReactNode;
}) {
  useEffect(() => {
    document.title = `${tab} · mnist-autoencoder`;
  }, [tab]);
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
      <div className="max-w-2xl">
        <h1 className="text-[1.75rem] leading-9 font-semibold tracking-tight">{title}</h1>
        {children && <p className="text-muted-foreground mt-1 text-[0.9375rem]">{children}</p>}
      </div>
      {action}
    </div>
  );
}
