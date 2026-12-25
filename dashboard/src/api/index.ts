import { useMemo } from 'react';
import { useQuery, type UseQueryOptions } from '@tanstack/react-query';
import type { Api } from './types';
import { httpApi } from './http';
import { mockApi } from './mock'; // <- remove this import (and the demo branch) to strip all synthetic data
import { useApp } from '../store';

export const getApi = (demo: boolean): Api => (demo ? mockApi : httpApi);
export const useApi = (): Api => {
  const demo = useApp((s) => s.demo);
  return useMemo(() => getApi(demo), [demo]);
};
/** Query bound to the active adapter; cache is separated per adapter so demo data never leaks into real views. */
export function useQ<T>(key: unknown[], fn: (api: Api) => Promise<T>, opts?: Partial<UseQueryOptions<T>>) {
  const api = useApi();
  return useQuery<T>({ queryKey: [...key, api.kind], queryFn: () => fn(api), retry: false, ...opts } as UseQueryOptions<T>);
}
