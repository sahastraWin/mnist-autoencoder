import { Button } from "@/components/ui/button";

/** An empty strip of film, until there is something to put on it. */
export function Loading({ what }: { what: string }) {
  return (
    <div className="appear py-16" role="status">
      <div className="bg-film mx-auto max-w-sm px-2" aria-hidden>
        <div className="holes -mx-2" />
        <div className="grid grid-cols-5 gap-1.5 py-1">
          {Array.from({ length: 5 }, (_, i) => (
            <div
              key={i}
              className="aspect-square animate-pulse bg-white/12"
              style={{ animationDelay: `${i * 120}ms` }}
            />
          ))}
        </div>
        <div className="holes -mx-2" />
      </div>
      <p className="text-muted-foreground mt-4 text-center">Loading {what}</p>
    </div>
  );
}

export function Failed({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div className="mx-auto max-w-md py-24 text-center" role="alert">
      <p className="text-destructive text-base font-medium">{message}</p>
      {message.startsWith("The model server") && (
        <p className="text-muted-foreground mt-2">
          Start it with <code className="bg-muted rounded px-1.5 py-0.5">python main.py serve</code>
        </p>
      )}
      <Button className="mt-5 h-10 px-4" onClick={onRetry}>
        Try again
      </Button>
    </div>
  );
}
