"use client";
import { createContext, useContext } from "react";
import { useTwin } from "./useTwin";

type Twin = ReturnType<typeof useTwin>;
const Ctx = createContext<Twin | null>(null);

// One WebSocket for the whole app, so the sidebar and the pages show the same state.
export function TwinProvider({ children }: { children: React.ReactNode }) {
  const twin = useTwin();
  return <Ctx.Provider value={twin}>{children}</Ctx.Provider>;
}

export function useTwinContext(): Twin {
  const v = useContext(Ctx);
  if (!v) throw new Error("useTwinContext must be used inside TwinProvider");
  return v;
}
