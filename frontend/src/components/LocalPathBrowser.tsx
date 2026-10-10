import { ArrowRight, ChevronUp, FileText, Folder, HardDrive, Headphones, Loader2, Video, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { api } from "../api/client";
import type { LocalPathBrowseResponse } from "../api/types";
import { hasKnownFileExtension, inferTaskMode } from "../ui/taskHelpers";

export function LocalPathBrowser({
  backendUrl,
  directory,
  initialPath,
  onSelect,
  onClose,
}: {
  backendUrl: string;
  directory: boolean;
  initialPath: string;
  onSelect: (path: string) => void;
  onClose: () => void;
}) {
  const [listing, setListing] = useState<LocalPathBrowseResponse>();
  const [navigationPath, setNavigationPath] = useState(initialPath);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string>();
  const requestGeneration = useRef(0);
  const dialogRef = useRef<HTMLElement>(null);
  const previousFocus = useRef<HTMLElement | null>(document.activeElement as HTMLElement | null);

  const browse = useCallback(async (path?: string) => {
    const generation = ++requestGeneration.current;
    setLoading(true);
    setError(undefined);
    try {
      const next = await api.browseLocalPaths({ path: path?.trim() || undefined }, backendUrl);
      if (generation !== requestGeneration.current) return;
      setListing(next);
      setNavigationPath(next.current_path);
    } catch (browseError) {
      if (generation !== requestGeneration.current) return;
      setListing(undefined);
      setError(browseError instanceof Error ? browseError.message : String(browseError));
    } finally {
      if (generation === requestGeneration.current) setLoading(false);
    }
  }, [backendUrl]);

  useEffect(() => {
    void browse(initialPath);
  }, [browse, initialPath]);

  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = previousOverflow;
      previousFocus.current?.focus({preventScroll: true});
    };
  }, []);

  const entries = useMemo(
    () => (listing?.entries ?? []).filter((entry) => entry.is_dir || (!directory && hasKnownFileExtension(entry.path))),
    [directory, listing?.entries],
  );

  return (
    <div className="service-dialog-backdrop" role="presentation" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <section ref={dialogRef} className="local-path-browser" role="dialog" aria-modal="true" aria-labelledby="local-path-browser-title" onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          onClose();
          return;
        }
        if (event.key !== "Tab") return;
        const focusable = Array.from(dialogRef.current?.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ) ?? []);
        if (!focusable.length) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }}>
        <header className="local-path-browser-header">
          <div>
            <span>本机路径</span>
            <h3 id="local-path-browser-title">{directory ? "选择目录" : "选择媒体或字幕文件"}</h3>
          </div>
          <button className="icon-button" type="button" aria-label="关闭本机路径浏览器" onClick={onClose}>
            <X size={17} />
          </button>
        </header>

        <div className="local-path-toolbar">
          <button className="icon-button" type="button" aria-label="返回上级目录" title="返回上级目录" disabled={!listing?.parent_path || loading} onClick={() => void browse(listing?.parent_path ?? undefined)}>
            <ChevronUp size={18} />
          </button>
          <input autoFocus aria-label="当前本机路径" value={navigationPath} onChange={(event) => setNavigationPath(event.target.value)} onKeyDown={(event) => {
            if (event.key === "Enter") void browse(navigationPath);
          }} />
          <button className="icon-button" type="button" aria-label="转到本机路径" title="转到" disabled={loading || !navigationPath.trim()} onClick={() => void browse(navigationPath)}>
            {loading ? <Loader2 size={17} className="spin" /> : <ArrowRight size={17} />}
          </button>
        </div>

        {listing?.roots.length ? <div className="local-path-roots" aria-label="本机磁盘">
          {listing.roots.map((root) => (
            <button key={root} type="button" onClick={() => void browse(root)} disabled={loading}>
              <HardDrive size={15} />
              {root}
            </button>
          ))}
        </div> : null}

        {error ? <div className="local-path-error" role="alert">{error}</div> : null}
        <div className="local-path-entries" aria-label="本机路径内容">
          {loading ? <div className="local-path-empty"><Loader2 size={18} className="spin" />正在读取</div> : entries.length ? entries.map((entry) => {
            const mode = entry.is_dir ? "batch" : inferTaskMode(entry.path);
            const EntryIcon = entry.is_dir ? Folder : mode === "subtitle" ? FileText : mode === "audio" ? Headphones : Video;
            return (
              <button key={entry.path} type="button" aria-label={entry.name} onClick={() => {
                if (entry.is_dir) {
                  void browse(entry.path);
                } else {
                  onSelect(entry.path);
                }
              }}>
                <EntryIcon size={17} />
                <span>{entry.name}</span>
              </button>
            );
          }) : <div className="local-path-empty">此目录中没有可选内容</div>}
        </div>

        <footer className="local-path-browser-footer">
          {listing?.truncated ? <span>仅显示前 500 项</span> : <span>{entries.length} 项</span>}
          <div>
            <button type="button" onClick={onClose}>取消</button>
            {directory ? <button className="primary-compact" type="button" disabled={!listing || loading} onClick={() => listing && onSelect(listing.current_path)}>选择当前目录</button> : null}
          </div>
        </footer>
      </section>
    </div>
  );
}
