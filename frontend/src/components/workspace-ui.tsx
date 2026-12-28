import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { Eye, EyeOff, LockKeyhole, Mail } from "lucide-react";

const dual = "(horizontal-viewport-segments: 2)";
const compact = "(max-width: 899px), (vertical-viewport-segments: 2)";
const medium = "(max-width: 1199px)";

function currentLayout() {
  if (window.matchMedia(dual).matches) return "dual";
  if (window.matchMedia(compact).matches) return "compact";
  return window.matchMedia(medium).matches ? "medium" : "wide";
}

function subscribe(resize: () => void) {
  const queries = [dual, compact, medium].map(query => window.matchMedia(query));
  queries.forEach(query => query.addEventListener("change", resize));
  return () => queries.forEach(query => query.removeEventListener("change", resize));
}

export function useWorkspaceLayout() {
  const layout = useSyncExternalStore(subscribe, currentLayout, () => "compact");
  // A drawer belongs to the layout that opened it. Never leave the page
  // inert behind an invisible dialog after rotation or unfolding.
  type Drawer = "navigation" | "context" | "options" | null;
  const [open, setOpen] = useState<{ layout: string; name: Drawer }>({ layout, name: null });
  if (open.layout !== layout) setOpen({ layout, name: null });
  return { layout, drawer: open.name, setDrawer: (name: Drawer) => setOpen({ layout, name }) };
}

// Safari can shrink just the visual viewport while the keyboard is open.
// Leave pinch zoom and native scrolling alone.
export function useVisibleHeight() {
  useEffect(() => {
    const viewport = window.visualViewport;
    if (!viewport) return;
    const root = document.documentElement;
    const update = () => {
      if (Math.abs(viewport.scale - 1) >= 0.01) return;
      // During rotation WebKit can deliver the viewport event a frame late.
      // Let dynamic CSS units track the screen except while an inset is real.
      if (viewport.height < root.clientHeight - 1) {
        root.style.setProperty("--visible-height", viewport.height + "px");
      } else {
        root.style.removeProperty("--visible-height");
      }
      root.style.setProperty("--view-top", viewport.offsetTop + "px");
    };
    update();
    window.addEventListener("resize", update);
    viewport.addEventListener("resize", update);
    viewport.addEventListener("scroll", update);
    return () => {
      window.removeEventListener("resize", update);
      viewport.removeEventListener("resize", update);
      viewport.removeEventListener("scroll", update);
      root.style.removeProperty("--visible-height");
      root.style.removeProperty("--view-top");
    };
  }, []);
}

export function Overlay({ name, side, close, children }: {
  name: string; side: "left" | "right" | "center"; close: () => void; children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog ref={ref} aria-label={name} className={`workspace-overlay overlay-${side}`}
    onCancel={event => { event.preventDefault(); close(); }} onClick={event => { if (event.target === event.currentTarget) close(); }}>
    {children}
  </dialog>;
}

export function Brand({ iconOnly = false }: { iconOnly?: boolean }) {
  return <span className="nivaru-brand">
    <svg viewBox="0 0 42 42" width="36" height="36" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2.7">
      {[0, 60, 120].map(angle => <ellipse key={angle} cx="21" cy="21" rx="8.8" ry="19" transform={`rotate(${angle} 21 21)`} />)}
    </svg>
    {!iconOnly && <span>Nivaru</span>}
  </span>;
}

// A resolution-independent family of curves keeps the artwork crisp on
// high-density screens without downloading large images or running animations.
export function OrbitArt() {
  return <svg className="orbit-art" viewBox="-300 -270 600 540" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="orbit-ink" gradientTransform="rotate(28 .5 .5)">
        <stop stopColor="#88e6fb" />
        <stop offset=".35" stopColor="#8da6ff" />
        <stop offset=".66" stopColor="#737bff" />
        <stop offset="1" stopColor="#d4aaff" />
      </linearGradient>
    </defs>
    <g stroke="url(#orbit-ink)" strokeWidth="0.95" transform="rotate(-24)">
      {Array.from({ length: 88 }, (_, n) => {
        const t = n * Math.PI / 44;
        const x = Math.cos(t) * 58;
        const y = Math.sin(t) * 60;
        return <ellipse key={n} cx={x} cy={y} rx={190 + y / 2} ry={99 - x / 3}
          opacity={0.62 + Math.cos(t) / 4} transform={`rotate(${n * 360 / 88})`} />;
      })}
    </g>
  </svg>;
}

export function Credentials({ registering, email, password, setEmail, setPassword }: {
  registering: boolean; email: string; password: string; setEmail: (value: string) => void; setPassword: (value: string) => void;
}) {
  const [visible, setVisible] = useState(false);
  return <>
    <label>Email address
      <span className="auth-field"><Mail size={18} />
        <input name="email" type="email" autoComplete="email" autoCapitalize="none" spellCheck={false}
          placeholder="you@example.com" value={email} onChange={event => setEmail(event.target.value)} required />
      </span>
    </label>
    <div className="password-field">
      <label htmlFor="auth-password">Password</label>
      <div className="auth-field">
        <LockKeyhole size={18} />
        <input id="auth-password" type={visible ? "text" : "password"} minLength={registering ? 10 : 1}
          autoComplete={registering ? "new-password" : "current-password"} placeholder="Enter your password"
          value={password} onChange={event => setPassword(event.target.value)} required />
        <button type="button" aria-label={visible ? "Hide password" : "Show password"} onClick={() => setVisible(!visible)}>
          {visible ? <EyeOff size={18} /> : <Eye size={18} />}
        </button>
      </div>
    </div>
  </>;
}
