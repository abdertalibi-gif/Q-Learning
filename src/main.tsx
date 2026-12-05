/**
 * @file main.tsx
 * @description Point d'entrée React de l'application web GridPath Q-Learning.
 * Monte le composant racine {@link App} dans l'élément `#root` du document HTML.
 */

import {createRoot} from 'react-dom/client';
import App from './App.tsx';
import './index.css';

createRoot(document.getElementById('root')!).render(<App />);
