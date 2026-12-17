// -----------------------------------------------------------------------------------------------------------------
// ADIOS2 (BP) writer for meshes and grid functions in the layout of MFEM's adios2stream ("MFEM ADIOS2 BP v0.2" with
// a vtk.xml schema, read by ParaView's ADIOS2 VTX reader), for meshes that change between steps.
//
// mfem::adios2stream sizes each field variable once, at its first Save: after the mesh changes (adaptive refinement)
// engine.Put returns a buffer of the old size and the refined loop writes past it. Its IO object is private, so this
// cannot be fixed from outside. ADIOS2Writer resizes every local-array variable (mesh and fields) in every step, so
// one file holds all steps on all meshes. For an unchanged mesh the data are the same as adios2stream's.
//
// Only adios2stream's default mode is implemented: refined (RefinedData = true) point data, one element type.
// Each rank writes its local mesh as one block. Per step:
//     writer.BeginStep();
//     writer.WriteMesh(mesh);
//     writer.SetCycle(step);                       // and/or SetTime(t)
//     writer.WritePointData(u, "disp");            // u must live on `mesh`
//     writer.EndStep();
// -----------------------------------------------------------------------------------------------------------------

#ifndef MFEMPLUS_GENERAL_INPUTOUTPUT_ADIOS2_WRITER_HPP
#define MFEMPLUS_GENERAL_INPUTOUTPUT_ADIOS2_WRITER_HPP

#include "mfem.hpp"

#ifdef MFEM_USE_ADIOS2

#include <adios2.h>

#include <memory>
#include <set>
#include <string>

namespace mfemplus
{

class ADIOS2Writer
{
public:
    // file: output path (e.g. "out.bp"); engine: ADIOS2 engine type ("BP5", "BP4", ...).
    ADIOS2Writer(const std::string &file, MPI_Comm comm, const std::string &engine = "BP5");
    ~ADIOS2Writer();

    ADIOS2Writer(const ADIOS2Writer &) = delete;
    ADIOS2Writer &operator=(const ADIOS2Writer &) = delete;

    // Number of uniform subdivisions of each element (adios2stream::SetRefinementLevel; default 1, as there).
    void SetRefinementLevel(int level) { refinement_level = level; }
    // ADIOS2 engine parameter, e.g. ("FlushStepsCount", "5"). Call before the first BeginStep.
    void SetParameter(const std::string &key, const std::string &value) { io.SetParameter(key, value); }

    void BeginStep();
    void EndStep();
    // Writes the schema and closes the file. Called by the destructor if not done before.
    void Close();

    // Writes the (refined) mesh of this rank. Must be called in every step, before WritePointData.
    void WriteMesh(const mfem::Mesh &mesh);
    // Writes the values of gf at the refined mesh vertices as point data. gf's mesh must be the one passed to
    // WriteMesh in this step.
    void WritePointData(const mfem::GridFunction &gf, const std::string &name);

    void SetCycle(int cycle);
    void SetTime(double time);

private:
    // Defines a local-array variable or, if it exists, sets its size for this step.
    template <class T>
    adios2::Variable<T> LocalArray(const std::string &name, const adios2::Dims &count);
    template <class T>
    void DefineAttributeOnce(const std::string &name, const T &value, const std::string &variable = "");
    std::string VTKSchema() const;
    void WriteSchema();

    std::string file;
    std::unique_ptr<adios2::ADIOS> adios;
    adios2::IO io;
    adios2::Engine engine;

    int refinement_level = 1;
    bool in_step = false;
    bool transient = false;

    // Mesh written in the current step and the sizes of its refined version.
    const mfem::Mesh *step_mesh = nullptr;
    size_t nelements = 0;
    size_t nvertices = 0;

    std::set<std::string> point_data;
    std::string written_schema;
};

} // namespace mfemplus

#endif // MFEM_USE_ADIOS2

#endif // MFEMPLUS_GENERAL_INPUTOUTPUT_ADIOS2_WRITER_HPP
