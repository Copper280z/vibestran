// src/elements/element_factory.cpp
#include "elements/element_factory.hpp"
#include "elements/shell_quad4.hpp"
#include "elements/shell_tria3.hpp"
#include "elements/line_elements.hpp"
#include "elements/solid_elements.hpp"
#include "elements/solid_hexa8.hpp"
#include "elements/solid_hexa20.hpp"
#include "elements/solid_penta15.hpp"
#include "elements/midside_nodes.hpp"
#include <format>

namespace vibestran {

std::unique_ptr<ElementBase> make_element(const ElementData& data, const Model& model) {
    switch (data.type) {
        case ElementType::CQUAD4: {
            if (data.nodes.size() != 4)
                throw SolverError(std::format("CQUAD4 {} needs 4 nodes, got {}", data.id.value, data.nodes.size()));
            return std::make_unique<ShellQuad4>(data, model);
        }
        case ElementType::CTRIA3: {
            if (data.nodes.size() != 3)
                throw SolverError(std::format("CTRIA3 {} needs 3 nodes, got {}", data.id.value, data.nodes.size()));
            return std::make_unique<ShellTria3>(data, model);
        }
        case ElementType::CHEXA8: {
            if (data.nodes.size() != 8)
                throw SolverError(std::format("CHEXA8 {} needs 8 nodes, got {}", data.id.value, data.nodes.size()));
            std::array<NodeId,8> nids{data.nodes[0],data.nodes[1],data.nodes[2],data.nodes[3],
                                       data.nodes[4],data.nodes[5],data.nodes[6],data.nodes[7]};
            // ISOP blank/REDUCED/EAS: Q1/E21 enhanced strain; FULL: standard
            // displacement element; SRI: selectively reduced integration.
            const auto& prop = model.property(data.pid);
            if (std::holds_alternative<PSolid>(prop)) {
                if (std::get<PSolid>(prop).isop == SolidFormulation::SRI)
                    return std::make_unique<CHexa8>(data.id, data.pid, nids, model);
            }
            return std::make_unique<SolidHexa8>(data.id, data.pid, nids, model);
        }
        case ElementType::CHEXA20: {
            if (data.nodes.size() != 20)
                throw SolverError(std::format("CHEXA20 {} needs 20 node slots, got {}", data.id.value, data.nodes.size()));
            const auto nids = hexa20_node_array(data.nodes);
            // ISOP blank/REDUCED/EAS: projected assumed strain; FULL: standard
            // displacement element.  Both use 3x3x3 Gauss points (PSOLID IN
            // is not used: 2x2x2 has six spurious modes per element).
            return std::make_unique<SolidHexa20>(data.id, data.pid, nids, model);
        }
        case ElementType::CTETRA4: {
            if (data.nodes.size() != 4)
                throw SolverError(std::format("CTETRA4 {} needs 4 nodes, got {}", data.id.value, data.nodes.size()));
            std::array<NodeId,4> nids{data.nodes[0],data.nodes[1],data.nodes[2],data.nodes[3]};
            return std::make_unique<CTetra4>(data.id, data.pid, nids, model);
        }
        case ElementType::CPENTA6: {
            if (data.nodes.size() != 6)
                throw SolverError(std::format("CPENTA6 {} needs 6 nodes, got {}", data.id.value, data.nodes.size()));
            std::array<NodeId,6> nids{data.nodes[0],data.nodes[1],data.nodes[2],
                                       data.nodes[3],data.nodes[4],data.nodes[5]};
            // Dispatch based on solid formulation (default: EAS; there is no
            // separate full-integration CPENTA6, so FULL keeps the default).
            const auto& prop = model.property(data.pid);
            if (std::holds_alternative<PSolid>(prop)) {
                if (std::get<PSolid>(prop).isop == SolidFormulation::SRI)
                    return std::make_unique<CPenta6>(data.id, data.pid, nids, model);
            }
            return std::make_unique<CPenta6Eas>(data.id, data.pid, nids, model);
        }
        case ElementType::CPENTA15: {
            if (data.nodes.size() != 15)
                throw SolverError(std::format("CPENTA15 {} needs 15 node slots, got {}", data.id.value, data.nodes.size()));
            // ISOP blank/REDUCED/EAS: projected assumed strain; FULL: standard
            // displacement element.  Both use the 7-point triangle x 3-point
            // Gauss rule (PSOLID IN is not used: the 3 x 2 rule has three
            // spurious modes per element).
            return std::make_unique<SolidPenta15>(data.id, data.pid,
                                                  element_node_array<15>(data.nodes), model);
        }
        case ElementType::CTETRA10: {
            if (data.nodes.size() != 10)
                throw SolverError(std::format("CTETRA10 {} needs 10 nodes, got {}", data.id.value, data.nodes.size()));
            std::array<NodeId,10> nids{data.nodes[0],data.nodes[1],data.nodes[2],data.nodes[3],
                                        data.nodes[4],data.nodes[5],data.nodes[6],data.nodes[7],
                                        data.nodes[8],data.nodes[9]};
            return std::make_unique<CTetra10>(data.id, data.pid, nids, model);
        }
        case ElementType::CBAR:
        case ElementType::CBEAM: {
            if (data.nodes.size() != 2)
                throw SolverError(std::format("{} {} needs 2 nodes, got {}",
                    (data.type == ElementType::CBAR) ? "CBAR" : "CBEAM",
                    data.id.value, data.nodes.size()));
            return std::make_unique<CBarBeamElement>(data, model);
        }
        case ElementType::CROD:
        case ElementType::CONROD:
            return std::make_unique<CRodElement>(data, model);
        case ElementType::CBUSH: {
            if (data.nodes.size() != 2)
                throw SolverError(std::format("CBUSH {} needs 2 nodes, got {}",
                                              data.id.value, data.nodes.size()));
            std::array<NodeId,2> nids{data.nodes[0], data.nodes[1]};
            return std::make_unique<CBushElement>(data.id, data.pid, nids, model,
                                                  data.orientation, data.g0,
                                                  data.cid);
        }
        case ElementType::CELAS1:
        case ElementType::CELAS2:
            return std::make_unique<ScalarSpringElement>(data.type, data.id, data.pid,
                                                         data.nodes, data.components,
                                                         data.value, model,
                                                         data.stress_coefficient,
                                                         data.first_end_grounded);
        case ElementType::CMASS1:
        case ElementType::CMASS2:
            return std::make_unique<ScalarMassElement>(data.type, data.id, data.pid,
                                                       data.nodes, data.components,
                                                       data.value, model);
        case ElementType::CONM2:
            return std::make_unique<Conm2Element>(data, model);
        default:
            throw SolverError(std::format("Unsupported element type for element {}", data.id.value));
    }
}

} // namespace vibestran
