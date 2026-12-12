import { writeFileSync, copyFileSync } from 'node:fs';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const icons = require('lucide');
const names = ['library-big', 'search', 'history', 'chart-no-axes-combined', 'database', 'chevron-right',
  'panel-left', 'settings-2', 'square-pen', 'plus', 'sliders-horizontal', 'refresh-cw', 'file-text',
  'download', 'x', 'copy', 'arrow-up-right', 'arrow-down-right', 'arrow-right', 'clock', 'check', 'book-open'];
const symbols = names.map(name => {
  const key = name.replace(/(^|-)(\w)/g, (_, prefix, letter) => letter.toUpperCase());
  const parts = icons[key].map(([type, attrs]) => {
    const attributes = Object.entries(attrs).map(([key, value]) => `${key}="${value}"`).join(' ');
    return `<${type} ${attributes}/>`;
  });
  return `<symbol id="${name}" viewBox="0 0 24 24">${parts.join('')}</symbol>`;
});
const folder = new URL('../src/hymy_rag/static/', import.meta.url);
writeFileSync(new URL('icons.svg', folder), `<svg xmlns="http://www.w3.org/2000/svg">\n${symbols.join('\n')}\n</svg>\n`);
copyFileSync(require.resolve('lucide/LICENSE'), new URL('lucide-license.txt', folder));
