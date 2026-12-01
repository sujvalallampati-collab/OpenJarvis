import { useCallback, useEffect, useState } from 'react';
import { OctagonAlert } from 'lucide-react';
import { activateEmergencyStop, fetchSafeModeStatus } from '../lib/api';
import type { SafeModeStatus } from '../lib/api';

type EmergencyStopControlViewProps = {
  status: SafeModeStatus | null;
  busy?: boolean;
  error?: string;
  onStop: () => void;
};

export function EmergencyStopControlView({ status, busy = false, error = '', onStop }: EmergencyStopControlViewProps) {
  const stopped = status?.stopped === true;
  return (
    <div className="fixed top-2 right-24 z-50 flex max-w-[min(92vw,440px)] flex-col items-end gap-1">
      <button
        type="button"
        onClick={onStop}
        disabled={busy || stopped}
        aria-label={stopped ? 'Emergency stop active' : 'Stop all OpenJarvis actions'}
        aria-pressed={stopped}
        className="inline-flex min-h-10 items-center gap-2 rounded-lg border px-3 py-2 text-sm font-bold shadow-lg transition-colors focus-visible:outline focus-visible:outline-2 disabled:cursor-not-allowed"
        style={{
          background: stopped ? '#991b1b' : '#dc2626',
          borderColor: '#fecaca',
          color: '#fff',
          opacity: busy ? 0.75 : 1,
        }}
      >
        <OctagonAlert size={17} aria-hidden="true" />
        {busy ? 'Stopping…' : stopped ? 'STOPPED' : 'Emergency stop'}
      </button>
      {stopped && (
        <div role="status" aria-live="assertive" className="rounded-md bg-red-950 px-3 py-1.5 text-xs font-semibold text-white shadow">
          STOPPED — new actions are blocked
          {status?.running_actions ? ` · ${status.running_actions} action(s) still running` : ''}
        </div>
      )}
      {error && <div role="alert" className="rounded-md bg-red-950 px-3 py-1.5 text-xs text-white shadow">{error}</div>}
      {status && !status.shared && (
        <div role="alert" className="rounded-md bg-amber-950 px-3 py-1.5 text-xs text-white shadow">
          Shared stop status is unavailable
        </div>
      )}
    </div>
  );
}

export function EmergencyStopControl() {
  const [status, setStatus] = useState<SafeModeStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const refresh = useCallback(async () => {
    try {
      setStatus(await fetchSafeModeStatus());
      setError('');
    } catch {
      setError('Could not verify shared stop status. The stop button remains available.');
    }
  }, []);

  useEffect(() => {
    void refresh();
    const id = window.setInterval(() => void refresh(), 1500);
    const onFocus = () => void refresh();
    window.addEventListener('focus', onFocus);
    return () => {
      window.clearInterval(id);
      window.removeEventListener('focus', onFocus);
    };
  }, [refresh]);

  const stop = async () => {
    setBusy(true);
    setError('');
    try {
      const next = await activateEmergencyStop();
      setStatus(next);
      if (!next.shared) {
        setError('Stopped here, but the shared stop file could not be updated.');
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Emergency stop request failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <EmergencyStopControlView
      status={status}
      busy={busy}
      error={error}
      onStop={() => void stop()}
    />
  );
}
