# xrtoolz

The xarray side of the geostack in one install. This distribution holds no code: it installs the family, and each package is imported under its own name.

| Distribution | Import | Use it for |
| --- | --- | --- |
| `xrtoolz-ops` | `xrops` | Operator families on xarray: atm, ocn, budgets, geo, interpolate, metrics, transforms, viz |
| `geotoolz-products` | `geoproducts` | Readers; for xarray, the CMEMS, CDS, AEMET and local L2 archives (install the extra of the service, `geotoolz-products[cmems]`) |

```bash
pip install xrtoolz          # the whole family
pip install xrtoolz-ops      # only the operators
```
