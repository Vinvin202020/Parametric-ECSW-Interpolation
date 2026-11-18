#include <vector>
#include <utility>
#include <span>
#include <limits>
#include <cmath>

#include <FiniteElementSpace/ElementGeometry.hpp>
#include <mesh/cells.hpp>
#include <Common/Types.hpp>

template <CellType cellType>
typename ElementGeometry<cellType>::Point ElementGeometry<cellType>::map(const typename ElementGeometry<cellType>::Point& refPos, std::size_t elem) const
{
    const auto geomFunc = refCell.geometryBasisFunctions(refPos);

    const std::vector<std::size_t>& nodesID = mesh.getElement(elem);

    Vector<ReferenceCell<cellType>::spatialDim> output = Vector<ReferenceCell<cellType>::spatialDim>::Zero();

    for (size_t i(0); i < refCell.numVertices; ++i)
    {
        const Vector<ReferenceCell<cellType>::spatialDim>& vertPos = mesh.getNode(nodesID[i]);
        const double vertGeomFunc = geomFunc[i];

        output += (vertGeomFunc) * vertPos;
    }
    return output;
}

template <CellType cellType>
typename ElementGeometry<cellType>::Matrix ElementGeometry<cellType>::jacobian(const typename ElementGeometry<cellType>::Point& refPos, std::size_t elem) const
{
    const auto geomFuncGrad =
        refCell.geometryBasisGradients(refPos);

    const auto& nodesID = mesh.getElement(elem);

    Matrix output = Matrix::Zero();

    for (std::size_t k = 0; k < refCell.numVertices; ++k)
    {
        const Point& vertPos = mesh.getNode(nodesID[k]);
        const Point& vertGeomGrad = geomFuncGrad[k];

        output += vertPos * vertGeomGrad.transpose();
    }

    return output;
}

template <CellType cellType>
double ElementGeometry<cellType>::jacobianDeterminant(const typename ElementGeometry<cellType>::Point& refPos, std::size_t elem) const
{
    Matrix J = jacobian(refPos, elem);
    return J.determinant();
}

template <CellType cellType>
ElementGeometry<cellType>::Point ElementGeometry<cellType>::barycenter(std::size_t elem) const
{
    return map(refCell.barycenter(), elem);
}

template <CellType cellType>
double ElementGeometry<cellType>::squaredBarycentricDistance(std::size_t elem1, std::size_t elem2) const
{
    return (barycenter(elem1) - barycenter(elem2)).squaredNorm();
}

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

template <CellType cellType>
std::vector<std::pair<double, std::size_t>> ElementGeometry<cellType>::computeCutoffs(std::size_t refElem, std::size_t targetElem) const
{
    constexpr int dim = ReferenceCell<cellType>::spatialDim;

    static_assert(dim == 1 || dim == 2,
                  "computeCutoffs supports only 1D and 2D meshes.");

    using VectorType = Vector<dim>;

    struct ElementInterval
    {
        double lo;
        double hi;
        std::size_t elem;
    };

    // Tolerances are scaled to the mesh and trajectory.
    constexpr double relativeTol = 1e-12;
    constexpr double machineFactor = 64.0;

    const Point x0 = barycenter(refElem);
    const Point x1 = barycenter(targetElem);
    const VectorType delta = x1 - x0;
    const double deltaNorm = delta.norm();

    if (refElem >= mesh.numElements() ||
        targetElem >= mesh.numElements())
    {
        throw VerboseError(
            "Invalid element ID in computeCutoffs.",
            __FILE__, __LINE__);
    }

    if (refElem == targetElem)
        return {{1.0, refElem}};

    if (!std::isfinite(deltaNorm) || deltaNorm == 0.0)
    {
        throw VerboseError(
            "Distinct element barycentres coincide or are invalid.",
            __FILE__, __LINE__);
    }

    // Estimate a characteristic mesh length.
    double meshScale = deltaNorm;

    for (std::size_t e = 0; e < mesh.numElements(); ++e)
    {
        const auto& nodes = mesh.getElement(e);

        if constexpr (dim == 1)
        {
            const Point a = mesh.getNode(nodes[0]);
            const Point b = mesh.getNode(nodes[1]);
            meshScale = std::max(meshScale, (b - a).norm());
        }
        else
        {
            for (std::size_t i = 0; i < nodes.size(); ++i)
            {
                const Point a = mesh.getNode(nodes[i]);
                const Point b =
                    mesh.getNode(nodes[(i + 1) % nodes.size()]);

                meshScale = std::max(meshScale, (b - a).norm());
            }
        }
    }

    const double spatialTol = relativeTol * meshScale;
    const double parameterTol =
        std::max(machineFactor *
                     std::numeric_limits<double>::epsilon(),
                 spatialTol / deltaNorm);

    const auto cross2 = [](const Vector<2>& a,
                           const Vector<2>& b) -> double
    {
        return a[0] * b[1] - a[1] * b[0];
    };

    std::vector<ElementInterval> intervals;
    intervals.reserve(mesh.numElements());

    // ---------------------------------------------------------------
    // 1. Clip the trajectory against every element.
    // ---------------------------------------------------------------

    for (std::size_t e = 0; e < mesh.numElements(); ++e)
    {
        const auto& nodes = mesh.getElement(e);

        double lo = 0.0;
        double hi = 1.0;
        bool intersects = true;

        if constexpr (dim == 1)
        {
            const Point a = mesh.getNode(nodes[0]);
            const Point b = mesh.getNode(nodes[1]);

            const double xmin =
                std::min(a[0], b[0]) - spatialTol;
            const double xmax =
                std::max(a[0], b[0]) + spatialTol;

            const double d = delta[0];

            if (std::abs(d) <=
                machineFactor *
                    std::numeric_limits<double>::epsilon() *
                    deltaNorm)
            {
                intersects =
                    x0[0] >= xmin && x0[0] <= xmax;
            }
            else
            {
                const double t0 = (xmin - x0[0]) / d;
                const double t1 = (xmax - x0[0]) / d;

                lo = std::max(0.0, std::min(t0, t1));
                hi = std::min(1.0, std::max(t0, t1));

                intersects = lo <= hi + parameterTol;
            }
        }
        else
        {
            // Compute signed polygon area, translated to the first
            // vertex to reduce cancellation from large coordinates.
            const Point origin = mesh.getNode(nodes[0]);

            double twiceArea = 0.0;

            for (std::size_t i = 0; i < nodes.size(); ++i)
            {
                const Point a = mesh.getNode(nodes[i]);
                const Point b =
                    mesh.getNode(nodes[(i + 1) % nodes.size()]);

                const Vector<2> ar = a - origin;
                const Vector<2> br = b - origin;

                twiceArea += cross2(ar, br);
            }

            const double areaScale = meshScale * meshScale;

            if (std::abs(twiceArea) <= relativeTol * areaScale)
            {
                throw VerboseError(
                    "Degenerate 2D element encountered in computeCutoffs.",
                    __FILE__, __LINE__);
            }

            const double orientation =
                twiceArea > 0.0 ? 1.0 : -1.0;

            // Validate convexity. This clipping method requires a
            // convex polygon with consistently ordered vertices.
            for (std::size_t i = 0; i < nodes.size(); ++i)
            {
                const Point a = mesh.getNode(nodes[i]);
                const Point b =
                    mesh.getNode(nodes[(i + 1) % nodes.size()]);
                const Point c =
                    mesh.getNode(nodes[(i + 2) % nodes.size()]);

                const Vector<2> ab = b - a;
                const Vector<2> bc = c - b;

                const double turn = orientation * cross2(ab, bc);

                if (turn < -spatialTol * meshScale)
                {
                    throw VerboseError(
                        "Non-convex or inconsistently ordered element "
                        "encountered in computeCutoffs.",
                        __FILE__, __LINE__);
                }
            }

            // Clip [lo, hi] against each oriented edge half-space:
            //
            // orientation * cross(edge, x(t) - p) >= -spatialTol.
            //
            // This handles vertex crossings naturally: several
            // half-space constraints may become active at the same t.

            for (std::size_t i = 0;
                 i < nodes.size() && intersects;
                 ++i)
            {
                const Point p = mesh.getNode(nodes[i]);
                const Point q =
                    mesh.getNode(nodes[(i + 1) % nodes.size()]);

                const Vector<2> edge = q - p;
                const double edgeLength = edge.norm();

                if (edgeLength <= spatialTol)
                {
                    throw VerboseError(
                        "Degenerate edge encountered in computeCutoffs.",
                        __FILE__, __LINE__);
                }

                const double h0 =
                    orientation * cross2(edge, x0 - p) / edgeLength;

                const double hd =
                    orientation * cross2(edge, delta) / edgeLength;

                // h(t) = h0 + t * hd >= -spatialTol.
                const double parallelTol =
                    machineFactor *
                    std::numeric_limits<double>::epsilon() *
                    deltaNorm;

                if (std::abs(hd) <= parallelTol)
                {
                    // Parallel to the edge's supporting line.
                    // Either inside this half-space throughout,
                    // or outside it throughout.
                    if (h0 < -spatialTol)
                        intersects = false;

                    continue;
                }

                const double tBoundary =
                    (-spatialTol - h0) / hd;

                if (hd > 0.0)
                    lo = std::max(lo, tBoundary);
                else
                    hi = std::min(hi, tBoundary);

                if (lo > hi + parameterTol)
                    intersects = false;
            }

            lo = std::max(0.0, lo);
            hi = std::min(1.0, hi);

            if (lo > hi + parameterTol)
                intersects = false;
        }

        if (intersects && hi > lo)
            intervals.push_back({lo, hi, e});
    }

    // ---------------------------------------------------------------
    // 2. Collect and merge all crossing parameters.
    // ---------------------------------------------------------------

    std::vector<double> events;
    events.reserve(2 * intervals.size() + 2);
    events.push_back(0.0);
    events.push_back(1.0);

    for (const auto& interval : intervals)
    {
        events.push_back(interval.lo);
        events.push_back(interval.hi);
    }

    std::sort(events.begin(), events.end());

    std::vector<double> uniqueEvents;
    uniqueEvents.reserve(events.size());

    for (const double t : events)
    {
        if (uniqueEvents.empty() ||
            t - uniqueEvents.back() > parameterTol)
        {
            uniqueEvents.push_back(t);
        }
        else if (t >= 1.0 - parameterTol)
        {
            uniqueEvents.back() = 1.0;
        }
        else if (uniqueEvents.back() <= parameterTol)
        {
            uniqueEvents.back() = 0.0;
        }
    }

    if (uniqueEvents.front() != 0.0)
        uniqueEvents.insert(uniqueEvents.begin(), 0.0);

    if (uniqueEvents.back() != 1.0)
        uniqueEvents.push_back(1.0);

    // ---------------------------------------------------------------
    // 3. Assign each open interval to an element.
    // ---------------------------------------------------------------

    std::vector<std::pair<double, std::size_t>> cutoffs;

    for (std::size_t i = 0; i + 1 < uniqueEvents.size(); ++i)
    {
        const double left = uniqueEvents[i];
        const double right = uniqueEvents[i + 1];

        if (right - left <= parameterTol)
            continue;

        const double mid = left + 0.5 * (right - left);

        std::size_t owner = std::numeric_limits<std::size_t>::max();

        for (const auto& interval : intervals)
        {
            if (mid >= interval.lo - parameterTol &&
                mid <= interval.hi + parameterTol)
            {
                // Deterministic ownership when the trajectory lies
                // on a shared boundary: smallest element ID wins.
                owner = std::min(owner, interval.elem);
            }
        }

        if (owner == std::numeric_limits<std::size_t>::max())
        {
            throw VerboseError(
                "Trajectory leaves the mesh or has an uncovered interval.",
                __FILE__, __LINE__);
        }

        if (cutoffs.empty())
        {
            cutoffs.emplace_back(right, owner);
        }
        else if (cutoffs.back().second == owner)
        {
            // Merge adjacent intervals assigned to the same element.
            cutoffs.back().first = right;
        }
        else
        {
            cutoffs.emplace_back(right, owner);
        }
    }

    // ---------------------------------------------------------------
    // 4. Verify endpoint consistency.
    // ---------------------------------------------------------------

    if (cutoffs.empty())
    {
        throw VerboseError(
            "No positive-length trajectory intervals found.",
            __FILE__, __LINE__);
    }

    if (cutoffs.front().second != refElem)
    {
        throw VerboseError(
            "Trajectory does not start inside the reference element.",
            __FILE__, __LINE__);
    }

    if (cutoffs.back().second != targetElem)
    {
        throw VerboseError(
            "Trajectory does not end inside the target element.",
            __FILE__, __LINE__);
    }

    cutoffs.back().first = 1.0;

    return cutoffs;
}


template class ElementGeometry<CellType::LINE>;
template class ElementGeometry<CellType::TRIANGLE>;
template class ElementGeometry<CellType::QUADRILATERAL>;