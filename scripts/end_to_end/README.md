End-to-End Simulation Test
==========================

A full end-to-end simulation for the SOTRP.

1. Create a LightcurveDB database and seed 128 sources in the simulated field.
2. Start LightServe on port 8000 for catalog reads and LightGest on port 8001 for observation writes.
3. Run the time-domain pipeline using the sources registered in that database.

Run `bash run.sh` from this directory. The APIs stay available after the pipeline finishes.
To view the results, run `npm install` and then `VITE_SERVICE_URL=http://localhost:8000 npm run dev` from the LightView checkout.
