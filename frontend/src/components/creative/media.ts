export function tabUrl(value: string) {
  try {
    const url = new URL(value.trim());
    if (url.protocol !== "https:" || url.username || url.password || url.port) return "";
    if (["www.youtube.com", "youtube.com", "m.youtube.com"].includes(url.hostname)) {
      const id = url.pathname === "/watch" ? url.searchParams.get("v") : url.pathname.match(/^\/shorts\/([\w-]+)\/?$/)?.[1];
      if (id && /^[\w-]{11}$/.test(id)) return "https://www.youtube.com/watch?v=" + id;
    }
    if (url.hostname === "youtu.be" && /^\/[\w-]{11}$/.test(url.pathname)) return "https://www.youtube.com/watch?v=" + url.pathname.slice(1);
    if (["www.instagram.com", "instagram.com"].includes(url.hostname) && /^\/reel\/[\w-]+\/?$/.test(url.pathname))
      return "https://www.instagram.com" + url.pathname;
  } catch { /* Wait for a complete, supported link. */ }
  return "";
}
