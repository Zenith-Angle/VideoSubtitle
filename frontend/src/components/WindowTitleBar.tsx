import { Copy, Minus, Square, X } from "lucide-react";
import { isTauri } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { useEffect, useState } from "react";

const desktop = isTauri();

export function WindowTitleBar({onRequestClose}: {onRequestClose?: () => Promise<boolean>}) {
  const [maximized, setMaximized] = useState(false);

  useEffect(() => {
    if (!desktop) return undefined;
    const window = getCurrentWindow();
    let disposed = false;
    let unlisten: (() => void) | undefined;

    const sync = () => window.isMaximized().then((value) => {
      if (!disposed) setMaximized(value);
    }).catch(() => undefined);

    void sync();
    window.onResized(sync).then((dispose) => {
      if (disposed) dispose();
      else unlisten = dispose;
    }).catch(() => undefined);

    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  if (!desktop) return null;

  const window = getCurrentWindow();
  const toggleMaximize = async () => {
    await window.toggleMaximize();
    setMaximized(await window.isMaximized());
  };

  return (
    <div className="window-titlebar" data-tauri-drag-region>
      <div
        className="window-drag-region"
        data-tauri-drag-region
        onDoubleClick={() => void toggleMaximize()}
        onMouseDown={(event) => {
          if (event.button === 0 && event.detail === 1) void window.startDragging();
        }}
      >
        <span className="window-app-mark"><img src="/videosubtitle-icon.png" alt="" /></span>
        <span className="window-app-name">VideoSubtitle</span>
        <span className="window-app-context">字幕工作台</span>
      </div>
      <div className="window-controls">
        <button type="button" onClick={() => void window.minimize()} aria-label="最小化" title="最小化">
          <Minus size={16} />
        </button>
        <button type="button" onClick={() => void toggleMaximize()} aria-label={maximized ? "还原" : "最大化"} title={maximized ? "还原" : "最大化"}>
          {maximized ? <Copy size={14} /> : <Square size={13} />}
        </button>
        <button className="window-close" type="button" onClick={async () => {if (!onRequestClose || await onRequestClose()) await window.close();}} aria-label="关闭" title="关闭">
          <X size={17} />
        </button>
      </div>
    </div>
  );
}
