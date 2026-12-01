import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const fetchMock = vi.fn<typeof fetch>();

class MemoryStorage {
  private store = new Map<string, string>();
  getItem(key: string): string | null { return this.store.get(key) ?? null; }
  setItem(key: string, value: string): void { this.store.set(key, String(value)); }
  removeItem(key: string): void { this.store.delete(key); }
  clear(): void { this.store.clear(); }
}

beforeEach(() => {
  vi.resetModules();
  vi.stubEnv('VITE_SUPABASE_ANON_KEY', 'test-anon-key');
  vi.stubGlobal('fetch', fetchMock);
  vi.stubGlobal('localStorage', new MemoryStorage());
  fetchMock.mockReset();
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe('Safe Mode API', () => {
  it('reads the shared emergency-stop state', async () => {
    fetchMock.mockResolvedValue(new Response(JSON.stringify({
      stopped: true, reason: 'from CLI', message: 'STOPPED', shared: true,
    }), { status: 200 }));
    const { fetchSafeModeStatus } = await import('./api');
    const status = await fetchSafeModeStatus();
    expect(status.stopped).toBe(true);
    expect(fetchMock).toHaveBeenCalledWith('/v1/managed-agents/safe-mode/status', { headers: {} });
  });

  it('activates the server and shared emergency stop', async () => {
    fetchMock.mockResolvedValue(new Response(JSON.stringify({
      stopped: true, reason: 'GUI stop', message: 'STOPPED', shared: true,
    }), { status: 200 }));
    const { activateEmergencyStop } = await import('./api');
    const status = await activateEmergencyStop();
    expect(status.shared).toBe(true);
    expect(fetchMock).toHaveBeenCalledWith('/v1/managed-agents/safe-mode/stop', {
      method: 'POST',
      headers: {},
    });
  });
});
