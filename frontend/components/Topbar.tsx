"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTwinContext } from "@/lib/TwinContext";

const LINKS = [
  { href: "/", label: "Meeting" },
  { href: "/rules", label: "Responsible use" },
];

export default function Topbar() {
  const path = usePathname();
  const { connected, runtime } = useTwinContext();
  const live = runtime?.status === "running";
  const status = !connected ? "Server offline" : live ? (runtime?.demo ? "Demo running" : "In a meeting") : "Ready";
  return (
    <header className="topbar">
      <div className="topbar-in">
        <Link href="/" className="brand">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/logo-mark.svg" width={34} height={34} alt="" />
          <span>Class<b>Twin</b></span>
        </Link>
        <nav className="topnav" aria-label="Main">
          {LINKS.map((l) => (
            <Link key={l.href} href={l.href} className={path === l.href ? "active" : ""} aria-current={path === l.href ? "page" : undefined}>
              {l.label}
            </Link>
          ))}
        </nav>
        <div className="topstatus" role="status">
          <span className={"dot" + (connected ? " on" : "") + (live ? " live" : "")} aria-hidden="true" />
          {status}
        </div>
      </div>
    </header>
  );
}
