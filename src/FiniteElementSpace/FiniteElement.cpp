#include <vector>

#include <FiniteElementSpace/FiniteElement.hpp>
#include <Common/Types.hpp>
#include <Common/CustomErrors.hpp>

double P1_Line::basisFunction(std::size_t i, const Vector<spatialDim>& position) const
{
    const double pos = position[0];

    switch (i)
    {
        case 0:
            return 1.0 - pos;

        case 1:
            return pos;

        default:
            throw VerboseError("P1_Line admits only two basis functions", __FILE__, __LINE__);
    }
}

Vector<1> P1_Line::basisGradient(std::size_t i, const Vector<spatialDim>& position) const
{
    const double pos = position[0];

    switch(i)
    {
        case 0:
            return Vector<spatialDim>(-1.0);

        case 1:
            return Vector<spatialDim>(1.0);

        default:
            throw VerboseError("P1_Line admits only two basis functions.", __FILE__, __LINE__);
    }   
}

double P1_Triangle::basisFunction(std::size_t i, const Vector<spatialDim>& position) const
{
    const double posX = position[0];
    const double posY = position[1];

    switch (i)
    {
        case 0:
            return 1.0 - posX - posY;
        case 1:
            return posX;
        case 2:
            return posY;
        default:
            throw VerboseError("P1_Triangle admits only three basis functions", __FILE__, __LINE__);
    }
}

Vector<2> P1_Triangle::basisGradient(std::size_t i, const Vector<spatialDim>& position) const
{
    const double posX = position[0];
    const double posY = position[1];
    
    switch (i)
    {
        case 0:
            return Vector<spatialDim>(-1.0, -1.0);
        case 1:
            return Vector<spatialDim>(1.0, 0.0);
        case 2:
            return Vector<spatialDim>(0.0, 1.0);
        default:
            throw VerboseError("P1_Triangle admits only three basis functions", __FILE__, __LINE__);
    }
}

double Q1_Quadrilateral::basisFunction(std::size_t i, const Vector<spatialDim>& position) const
{
    const double posX = position[0];
    const double posY = position[1];
    
    switch (i)
    {
        case 0:
            return 0.25 * (1.0 - posX) * (1.0 - posY);
        case 1:
            return 0.25 * (1.0 + posX) * (1.0 - posY);
        case 2:
            return 0.25 * (1.0 + posX) * (1.0 + posY);
        case 3:
            return 0.25 * (1.0 - posX) * (1.0 + posY);
        default:
            throw VerboseError("Q1_Quadrilateral admits only four basis functions", __FILE__, __LINE__);
    }
}

Vector<2> Q1_Quadrilateral::basisGradient(std::size_t i, const Vector<spatialDim>& position) const
{
    const double posX = position[0];
    const double posY = position[1];
    
    switch (i)
    {
        case 0:
            return Vector<spatialDim>(-0.25 * (1.0 - posY), -0.25 * (1.0 - posX));
        case 1:
            return Vector<spatialDim>(0.25 * (1.0 - posY), -0.25 * (1.0 + posX));
        case 2:
            return Vector<spatialDim>(0.25 * (1.0 + posY), 0.25 * (1.0 + posX));
        case 3:
            return Vector<spatialDim>(-0.25 * (1.0 + posY), 0.25 * (1.0 - posX));
        default:
            throw VerboseError("Q1_Quadrilateral admits only four basis functions", __FILE__, __LINE__);
    }
}