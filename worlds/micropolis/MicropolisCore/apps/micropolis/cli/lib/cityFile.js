// --city-file: load a .cty from the host disk instead of a builtin city.
import fs from 'node:fs';
import path from 'node:path';

// The city's name for output paths and headers: the file name without .cty.
export function cityFileName(cityFile) {
	return path.basename(cityFile).replace(/\.cty$/i, '');
}

// Copies the file into the engine's virtual filesystem and returns the path for loadCity().
export function installCityFile(engine, cityFile) {
	const name = `${cityFileName(cityFile)}.cty`;
	engine.FS_createDataFile('/', name, new Uint8Array(fs.readFileSync(cityFile)), true, false, false);
	return `/${name}`;
}
