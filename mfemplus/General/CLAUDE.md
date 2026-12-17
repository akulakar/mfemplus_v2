# General

Utilities not tied to one physics module.

## InputOutput (target `mfemplus::io`)
`ADIOS2Writer` (`adios2_writer.{hpp,cpp}`): writes meshes and grid functions to ADIOS2 BP in the layout of MFEM's
`adios2stream` ("MFEM ADIOS2 BP v0.2", same variables, attributes and `vtk.xml` schema, read by ParaView's ADIOS2 VTX
reader), for meshes that change between steps (adaptive refinement). Every step: `BeginStep`, `WriteMesh`,
`SetCycle`/`SetTime`, `WritePointData` per field, `EndStep`.
- Why not `adios2stream`: its `Save` defines each field variable once with a fixed size, so after the mesh grows
  `engine.Put` returns a span of the old size and the refined loop writes past it. Its `adios2::IO` is private, so it
  cannot be fixed from outside without patching MFEM. `ADIOS2Writer` calls `SetSelection` on every local-array
  variable (mesh and fields) each step.
- Only adios2stream's default mode: refined point data (`RefinedData = true`), one element type, no `FullData`.
  `SetRefinementLevel` default 1, as in adios2stream. `vtk.xml` is rewritten (allowModification) when the set of
  fields changes.
- Built only if the `adios2::adios2` target exists (and the code only if `MFEM_USE_ADIOS2`).
- Checked (from BacterialSwarmCracking_fem's OutputConverter, Python `adios2` reader): bit-identical to adios2stream on an
  unchanged mesh (all variables and attributes, 8 and 2 blocks); with a mesh that grows at step 3 each step equals
  adios2stream's per-mesh files; ParaView 5.13 VTX reader follows the changing mesh in one file.
