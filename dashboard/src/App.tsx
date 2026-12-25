import { HashRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import Shell from './components/Shell';
import Home from './features/Home';
import Watch from './features/Watch';
import Training from './features/Training';
import Compare from './features/Compare';
import Quantum from './features/Quantum';
import Models from './features/Models';
import Experiments from './features/Experiments';
import About from './features/About';
import Monitor from './features/Monitor';
import Benchmark from './features/Benchmark';

const qc = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false, retry: false } } });

export default function App() {
  return (
    <QueryClientProvider client={qc}>
      <HashRouter>
        <Routes>
          <Route element={<Shell />}>
            <Route index element={<Home />} />
            <Route path="watch" element={<Watch />} />
            <Route path="train" element={<Training />} />
            <Route path="compare" element={<Compare />} />
            <Route path="quantum" element={<Quantum />} />
            <Route path="models" element={<Models />} />
            <Route path="experiments" element={<Experiments />} />
            <Route path="monitor" element={<Monitor />} />
            <Route path="benchmark" element={<Benchmark />} />
            <Route path="about" element={<About />} />
          </Route>
        </Routes>
      </HashRouter>
    </QueryClientProvider>
  );
}
