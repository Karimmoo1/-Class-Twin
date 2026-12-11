"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTwinContext } from "@/lib/TwinContext";

const LINKS = [
  { href: "/", label: "Meeting" },
  { href: "/rules", label: "Responsible use" },
];

export default function Sidebar() {
  const path = usePathname();
  const { connected, runtime } = useTwinContext();
  const status = !connected ? "Server offline" : runtime?.status === "running" ? (runtime.demo ? "Demo running" : "In a meeting") : "Ready";
  return (
    <aside className="sidebar" aria-label="Class Twin">
      <Link href="/" className="sidebar-brand">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/logo-mark.svg" width={30} height={30} alt="" />
        <span>Class <span className="sidebar-brand-accent">Twin</span></span>
      </Link>
      <nav className="sidebar-nav" aria-label="Main">
        {LINKS.map((l) => (
          <Link key={l.href} href={l.href} className={path === l.href ? "active" : ""} aria-current={path === l.href ? "page" : undefined}>
            {l.label}
          </Link>
        ))}
      </nav>
      <div className="sidebar-account">
        <div className="sidebar-line"><span className={"dot" + (connected ? " on" : "")} aria-hidden="true" />{status}</div>
        <span className="sidebar-role">AI twin</span>
        <p className="sidebar-note">Runs only where everyone knows. Never for attendance or exams.</p>
      </div>
    </aside>
  );
}
