# Base weather files

Place these in `work/epw/base/` under the names below. They are not redistributed here; `epw_sha256.txt` confirms that you
have the same files used in the article.

| Name in this repository | Source file | Origin |
|---|---|---|
| `GDL.epw` | `MEX_JAL_Guadalajara-Santa.Maria.766130_TMYx.epw` | Climate.OneBuilding TMYx (climate.onebuilding.org) |
| `CUE.epw` | `MEX_MOR_Cuernavaca-Matamoros.Intl.AP.767260_TMYx.epw` | Climate.OneBuilding TMYx |
| `HMO.epw` | `MEX_SON_Hermosillo.761600_TMYx.epw` | Climate.OneBuilding TMYx |
| `CDMX.epw` | `MEX_CMX_.epw`, station Central 766800 | Weather file of the calibrated DesignBuilder model |
| `CDMX_IWEC.epw` | `MEX_Mexico.City.766790_IWEC.epw` | IWEC (comparison only) |

Future climates: Mexico City uses the monthly deltas in Tables 25-26 of Barceinas Xicoténcatl (2024). The other cities use the CMIP6 multi-model
median from the IPCC WGI Atlas regional land means (Guadalajara and Hermosillo = NCA, Cuernavaca = SCA), baseline 2005-2020,
periods 2041-2060 and 2071-2090. The values applied are in `work/epw/deltas.csv`.
