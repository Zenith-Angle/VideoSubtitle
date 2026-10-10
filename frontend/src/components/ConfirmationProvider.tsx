import { createContext, useContext, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

type Confirmation = {message: string; title?: string; confirmLabel?: string; cancelLabel?: string};
type Request = Confirmation & {resolve: (answer: boolean) => void; previousFocus: HTMLElement | null};
const ConfirmationContext = createContext<(options: Confirmation) => Promise<boolean>>(() => Promise.resolve(false));

export function useConfirmation() { return useContext(ConfirmationContext); }

export function ConfirmationProvider({children}: {children: ReactNode}) {
  const [request, setRequest] = useState<Request>();
  const pending = useRef<Request>();
  function confirm(options: Confirmation) {
    if (pending.current) return Promise.resolve(false);
    return new Promise<boolean>(resolve => {
      const next = {...options, resolve, previousFocus: document.activeElement as HTMLElement | null};
      pending.current = next;
      setRequest(next);
    });
  }
  function finish(answer: boolean) {
    const current = pending.current;
    pending.current = undefined;
    setRequest(undefined);
    current?.resolve(answer);
  }
  return <ConfirmationContext.Provider value={confirm}>{children}{request ? createPortal(
    <ConfirmationDialog request={request} finish={finish}/>, document.querySelector('.studio') || document.body,
  ) : null}</ConfirmationContext.Provider>;
}

function ConfirmationDialog({request, finish}: {request: Request; finish: (answer: boolean) => void}) {
  const cancelRef = useRef<HTMLButtonElement>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    cancelRef.current?.focus();
    return () => {
      document.body.style.overflow = overflow;
      if (request.previousFocus?.isConnected) request.previousFocus.focus({preventScroll: true});
    };
  }, [request]);
  return <div className="confirmation-backdrop" onMouseDown={event => {
    if (event.target === event.currentTarget) finish(false);
  }}>
    <section role="alertdialog" aria-modal="true" aria-labelledby="confirmation-title" aria-describedby="confirmation-message" className="confirmation-dialog" onKeyDown={event => {
      event.stopPropagation();
      if (event.key === 'Escape') {event.preventDefault(); finish(false);}
      if (event.key === 'Tab') {
        event.preventDefault();
        (document.activeElement === cancelRef.current ? confirmRef.current : cancelRef.current)?.focus();
      }
    }}>
      <h2 id="confirmation-title">{request.title || '确认操作'}</h2>
      <p id="confirmation-message">{request.message}</p>
      <div className="row-actions">
        <button ref={cancelRef} onClick={() => finish(false)}>{request.cancelLabel || '取消'}</button>
        <button className="button-primary" ref={confirmRef} onClick={() => finish(true)}>{request.confirmLabel || '确认'}</button>
      </div>
    </section>
  </div>;
}
