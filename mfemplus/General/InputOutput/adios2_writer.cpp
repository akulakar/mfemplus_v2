#include "mfemplus/General/InputOutput/adios2_writer.hpp"

#ifdef MFEM_USE_ADIOS2

namespace mfemplus
{

namespace
{

// VTK cell type of an MFEM geometry (as adios2stream::GLVISToVTKType).
uint32_t VTKType(mfem::Geometry::Type geom)
{
    switch (geom)
    {
    case mfem::Geometry::POINT:
        return 1;
    case mfem::Geometry::SEGMENT:
        return 3;
    case mfem::Geometry::TRIANGLE:
        return 5;
    case mfem::Geometry::SQUARE:
        return 9;
    case mfem::Geometry::TETRAHEDRON:
        return 10;
    case mfem::Geometry::CUBE:
        return 12;
    case mfem::Geometry::PRISM:
        return 13;
    default:
        return 0;
    }
}

} // namespace

ADIOS2Writer::ADIOS2Writer(const std::string &file, MPI_Comm comm, const std::string &engine_type)
    : file(file), adios(new adios2::ADIOS(comm)), io(adios->DeclareIO(file))
{
    io.SetEngine(engine_type);
}

ADIOS2Writer::~ADIOS2Writer()
{
    try
    {
        Close();
    }
    catch (...)
    {
    }
}

template <class T>
adios2::Variable<T> ADIOS2Writer::LocalArray(const std::string &name, const adios2::Dims &count)
{
    adios2::Variable<T> var = io.InquireVariable<T>(name);
    if (!var)
        return io.DefineVariable<T>(name, {}, {}, count);
    if (var.Count() != count)
        var.SetSelection({adios2::Dims(count.size(), 0), count});
    return var;
}

template <class T>
void ADIOS2Writer::DefineAttributeOnce(const std::string &name, const T &value, const std::string &variable)
{
    const std::string full = variable.empty() ? name : variable + "/" + name;
    if (!io.InquireAttribute<T>(full))
        io.DefineAttribute<T>(name, value, variable);
}

void ADIOS2Writer::BeginStep()
{
    MFEM_VERIFY(!in_step, "ADIOS2Writer: BeginStep inside a step");
    if (!engine)
        engine = io.Open(file, adios2::Mode::Write);
    engine.BeginStep();
    in_step = true;
    step_mesh = nullptr;
}

void ADIOS2Writer::EndStep()
{
    MFEM_VERIFY(in_step, "ADIOS2Writer: EndStep without BeginStep");
    WriteSchema();
    engine.EndStep();
    in_step = false;
    step_mesh = nullptr;
}

void ADIOS2Writer::Close()
{
    if (engine)
    {
        if (in_step)
            EndStep();
        WriteSchema();
        engine.Close();
        engine = adios2::Engine();
    }
}

void ADIOS2Writer::SetCycle(int cycle)
{
    MFEM_VERIFY(in_step, "ADIOS2Writer: SetCycle outside a step");
    adios2::Variable<int> var = io.InquireVariable<int>("CYCLE");
    if (!var)
        var = io.DefineVariable<int>("CYCLE");
    engine.Put(var, cycle);
}

void ADIOS2Writer::SetTime(double time)
{
    MFEM_VERIFY(in_step, "ADIOS2Writer: SetTime outside a step");
    adios2::Variable<double> var = io.InquireVariable<double>("TIME");
    if (!var)
        var = io.DefineVariable<double>("TIME");
    engine.Put(var, time);
    transient = true;
}

void ADIOS2Writer::WriteMesh(const mfem::Mesh &mesh)
{
    MFEM_VERIFY(in_step, "ADIOS2Writer: WriteMesh outside a step");
    MFEM_VERIFY(mesh.GetNE() > 0, "ADIOS2Writer: empty mesh");
    MFEM_VERIFY(!mesh.NURBSext, "ADIOS2Writer: NURBS meshes are not supported");

    const mfem::Geometry::Type geom = mesh.GetElementBaseGeometry(0);
    for (int e = 1; e < mesh.GetNE(); e++)
        MFEM_VERIFY(mesh.GetElementBaseGeometry(e) == geom, "ADIOS2Writer: mixed element types are not supported");

    // Format information (same as adios2stream).
    DefineAttributeOnce<std::string>("format", "MFEM ADIOS2 BP v0.2");
    DefineAttributeOnce<std::string>("format/version", "0.2");
    DefineAttributeOnce<std::string>("format/mfem_mesh", mesh.ncmesh ? "MFEM mesh v1.1" : "MFEM mesh v1.0");
    if (!io.InquireAttribute<std::string>("format/viz_tools"))
    {
        // adios2stream lists no viewer for nonconforming meshes.
        const std::string vtx[2] = {"ParaView: ADIOS2VTXReader", "VTK: vtkADIOS2VTXReader.h"};
        const std::string none[1] = {"NONE"};
        if (mesh.ncmesh)
            io.DefineAttribute<std::string>("format/viz_tools", none, 1);
        else
            io.DefineAttribute<std::string>("format/viz_tools", vtx, 2);
    }
    DefineAttributeOnce<uint32_t>("dimension", static_cast<uint32_t>(mesh.Dimension()));

    // Sizes of the refined mesh.
    mfem::RefinedGeometry *rg = mfem::GlobGeometryRefiner.Refine(geom, refinement_level, 1);
    MFEM_VERIFY(rg, "ADIOS2Writer: could not refine the element geometry");
    const size_t nv_elem = static_cast<size_t>(mfem::Geometries.GetVertices(geom)->GetNPoints());
    const size_t sub_per_elem = static_cast<size_t>(rg->RefGeoms.Size()) / nv_elem;
    const size_t pts_per_elem = static_cast<size_t>(rg->RefPts.GetNPoints());
    const size_t ne = static_cast<size_t>(mesh.GetNE());
    const size_t sdim = static_cast<size_t>(mesh.SpaceDimension());
    nelements = ne * sub_per_elem;
    nvertices = ne * pts_per_elem;

    // Variables, in the order adios2stream defines them.
    adios2::Variable<uint32_t> var_ne = io.InquireVariable<uint32_t>("NumOfElements");
    if (!var_ne)
        var_ne = io.DefineVariable<uint32_t>("NumOfElements", {adios2::LocalValueDim});
    adios2::Variable<uint32_t> var_types = io.InquireVariable<uint32_t>("types");
    if (!var_types)
        var_types = io.DefineVariable<uint32_t>("types");
    adios2::Variable<uint64_t> var_conn = LocalArray<uint64_t>("connectivity", {nelements, nv_elem + 1});
    adios2::Variable<int32_t> var_attr = LocalArray<int32_t>("attribute", {nelements});
    adios2::Variable<uint32_t> var_nv = io.InquireVariable<uint32_t>("NumOfVertices");
    if (!var_nv)
        var_nv = io.DefineVariable<uint32_t>("NumOfVertices", {adios2::LocalValueDim});
    adios2::Variable<double> var_vert = LocalArray<double>("vertices", {nvertices, sdim});

    engine.Put(var_ne, static_cast<uint32_t>(nelements));
    engine.Put(var_nv, static_cast<uint32_t>(nvertices));
    engine.Put(var_types, VTKType(geom));

    adios2::Variable<double>::Span vert = engine.Put<double>(var_vert);
    adios2::Variable<uint64_t>::Span conn = engine.Put<uint64_t>(var_conn);
    adios2::Variable<int32_t>::Span attr = engine.Put<int32_t>(var_attr);

    const mfem::Array<int> &sub = rg->RefGeoms;
    mfem::DenseMatrix pmat;
    size_t ov = 0, oc = 0, oa = 0, point_id = 0;
    for (int e = 0; e < mesh.GetNE(); e++)
    {
        // Mesh is const-correct for GetElementTransformation only through the non-const overload.
        const_cast<mfem::Mesh &>(mesh).GetElementTransformation(e)->Transform(rg->RefPts, pmat);
        MFEM_ASSERT(static_cast<size_t>(pmat.Height()) == sdim, "unexpected point dimension");
        for (int i = 0; i < pmat.Width(); i++)
            for (int j = 0; j < pmat.Height(); j++)
                vert[ov + i * pmat.Height() + j] = pmat(j, i);
        ov += static_cast<size_t>(pmat.Width() * pmat.Height());

        const int32_t a = static_cast<int32_t>(mesh.GetAttribute(e));
        for (int v = 0; v < sub.Size();)
        {
            conn[oc++] = static_cast<uint64_t>(nv_elem);
            attr[oa++] = a;
            for (size_t k = 0; k < nv_elem; k++, v++)
                conn[oc++] = static_cast<uint64_t>(point_id + sub[v]);
        }
        point_id += pts_per_elem;
    }
    step_mesh = &mesh;
}

void ADIOS2Writer::WritePointData(const mfem::GridFunction &gf, const std::string &name)
{
    MFEM_VERIFY(in_step, "ADIOS2Writer: WritePointData outside a step");
    MFEM_VERIFY(step_mesh, "ADIOS2Writer: call WriteMesh in this step before WritePointData");
    const mfem::FiniteElementSpace *fes = gf.FESpace();
    const mfem::Mesh *mesh = fes->GetMesh();
    MFEM_VERIFY(mesh == step_mesh, "ADIOS2Writer: '" << name << "' does not live on the mesh written in this step");

    const size_t ncomp = static_cast<size_t>(gf.VectorDim());
    adios2::Variable<double> var = (ncomp == 1) ? LocalArray<double>(name, {nvertices})
                                                : LocalArray<double>(name, {nvertices, ncomp});
    DefineAttributeOnce<std::string>("FiniteElementSpace", fes->FEColl()->Name(), name);
    point_data.insert(name);

    adios2::Variable<double>::Span span = engine.Put<double>(var);
    size_t offset = 0;
    mfem::DenseMatrix tr;
    if (ncomp == 1)
    {
        mfem::Vector vals;
        for (int e = 0; e < mesh->GetNE(); e++)
        {
            mfem::RefinedGeometry *rg =
                mfem::GlobGeometryRefiner.Refine(mesh->GetElementBaseGeometry(e), refinement_level, 1);
            gf.GetValues(e, rg->RefPts, vals, tr);
            for (int i = 0; i < vals.Size(); i++)
                span[offset + i] = vals(i);
            offset += static_cast<size_t>(vals.Size());
        }
    }
    else
    {
        mfem::DenseMatrix vals;
        for (int e = 0; e < mesh->GetNE(); e++)
        {
            mfem::RefinedGeometry *rg =
                mfem::GlobGeometryRefiner.Refine(mesh->GetElementBaseGeometry(e), refinement_level, 1);
            gf.GetVectorValues(e, rg->RefPts, vals, tr);
            for (int i = 0; i < vals.Width(); i++)
                for (int j = 0; j < vals.Height(); j++)
                    span[offset + i * vals.Height() + j] = vals(j, i);
            offset += static_cast<size_t>(vals.Width() * vals.Height());
        }
    }
    MFEM_VERIFY(offset == nvertices * ncomp, "ADIOS2Writer: '" << name << "' has " << offset << " values, expected "
                                                                << nvertices * ncomp);
}

std::string ADIOS2Writer::VTKSchema() const
{
    // Same text as adios2stream::VTKSchema.
    std::string s = R"(
<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.2" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="NumOfVertices" NumberOfCells="NumOfElements">
      <Points>
        <DataArray Name="vertices" />)";
    s += R"(
      </Points>
	  <CellData>
        <DataArray Name="attribute" />
	  </CellData>
      <Cells>
        <DataArray Name="connectivity" />
        <DataArray Name="types" />
      </Cells>
      <PointData>)";
    if (point_data.empty())
        s += "\n";
    else
        for (const std::string &p : point_data)
            s += "        <DataArray Name=\"" + p + "\"/>\n";
    if (transient)
    {
        s += "        <DataArray Name=\"TIME\">\n";
        s += "          TIME\n";
        s += "        </DataArray>\n";
    }
    s += R"(
       </PointData>
       </Piece>
     </UnstructuredGrid>
   </VTKFile>)";
    return s;
}

void ADIOS2Writer::WriteSchema()
{
    const std::string schema = VTKSchema();
    if (schema == written_schema)
        return;
    // allowModification: a field added in a later step updates the schema.
    io.DefineAttribute<std::string>("vtk.xml", schema, "", "/", true);
    written_schema = schema;
}

} // namespace mfemplus

#endif // MFEM_USE_ADIOS2
