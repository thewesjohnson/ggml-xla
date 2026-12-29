// mosaic_emit.h: write a Mosaic body from its structure, as Pallas traces it: ops in program order, constants inline,
// printed in MLIR's generic form. Value names follow MLIR's printer: a block's arguments and results are numbered before
// its ops' regions, and each region starts from its parent block's counts (siblings reuse the same numbers).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace emit {

struct Block;

struct Op {
    std::string                                      name, attrs;  // attrs: the text inside {}, "" for none
    std::vector<int>                                 operands;     // value ids
    std::vector<int>                                 results;      // value ids, one group printed as %N or %N:k
    std::vector<std::vector<std::unique_ptr<Block>>> regions;
};

struct Block {
    std::vector<int>                 args;
    std::vector<std::unique_ptr<Op>> ops;
};

struct Builder {
    std::vector<std::string> types;  // each value's type, by id
    std::vector<Block *>     at;     // the block ops go into, innermost last

    int value(const std::string & type) {
        types.push_back(type);
        return (int) types.size() - 1;
    }

    const std::string & type(int v) const { return types[v]; }

    // append an op with the given result types. Returns its first result id (-1 for none)
    Op * add(const std::string &              name,
             std::vector<int>                 operands,
             const std::vector<std::string> & rtypes,
             std::string                      attrs = "") {
        auto op      = std::make_unique<Op>();
        op->name     = name;
        op->operands = std::move(operands);
        op->attrs    = std::move(attrs);
        for (auto & t : rtypes) {
            op->results.push_back(value(t));
        }
        Op * p = op.get();
        at.back()->ops.push_back(std::move(op));
        return p;
    }

    int op(const std::string & name, std::vector<int> operands, const std::string & rtype, std::string attrs = "") {
        return add("stable_mosaic." + name, std::move(operands), { rtype }, std::move(attrs))->results[0];
    }

    void op0(const std::string & name, std::vector<int> operands, std::string attrs = "") {
        add("stable_mosaic." + name, std::move(operands), {}, std::move(attrs));
    }

    // a region of one block with these argument types. The block becomes current until end()
    Block * begin(Op * op, int region, const std::vector<std::string> & argtypes = {}) {
        if ((int) op->regions.size() <= region) {
            op->regions.resize(region + 1);
        }
        op->regions[region].push_back(std::make_unique<Block>());
        Block * b = op->regions[region].back().get();
        for (auto & t : argtypes) {
            b->args.push_back(value(t));
        }
        at.push_back(b);
        return b;
    }

    void end() { at.pop_back(); }

    // ---- the printer ----
    std::vector<std::string> names;

    void number(Block & b, int & nv, int & na) {
        for (int a : b.args) {
            names[a] = "%arg" + std::to_string(na++);
        }
        for (auto & o : b.ops) {
            if (o->results.empty()) {
                continue;
            }
            std::string n = "%" + std::to_string(nv++);
            if (o->results.size() == 1) {
                names[o->results[0]] = n;
            } else {
                for (size_t i = 0; i < o->results.size(); i++) {
                    names[o->results[i]] = n + "#" + std::to_string(i);
                }
            }
        }
    }

    static std::string tuple(const std::vector<std::string> & t, bool paren_one) {
        if (t.size() == 1 && !paren_one) {
            return t[0];
        }
        std::string s = "(";
        for (size_t i = 0; i < t.size(); i++) {
            s += (i ? ", " : "") + t[i];
        }
        return s + ")";
    }

    void print_block(std::string & o, Block & b, int nv, int na, int indent, bool header) {
        number(b, nv, na);
        std::string pad(indent, ' ');
        if (header && !b.args.empty()) {
            o += std::string(indent - 2, ' ') + "^bb0(";
            for (size_t i = 0; i < b.args.size(); i++) {
                o += (i ? ", " : "") + names[b.args[i]] + ": " + type(b.args[i]);
            }
            o += "):\n";
        }
        for (auto & op : b.ops) {
            o += pad;
            if (!op->results.empty()) {
                std::string n = names[op->results[0]];
                if (op->results.size() > 1) {
                    n = n.substr(0, n.find('#')) + ":" + std::to_string(op->results.size());
                }
                o += n + " = ";
            }
            o += "\"" + op->name + "\"(";
            std::vector<std::string> ot, rt;
            for (size_t i = 0; i < op->operands.size(); i++) {
                o += (i ? ", " : "") + names[op->operands[i]];
                ot.push_back(type(op->operands[i]));
            }
            o += ")";
            for (int r : op->results) {
                rt.push_back(type(r));
            }
            if (!op->regions.empty()) {
                o += " (";
                for (size_t r = 0; r < op->regions.size(); r++) {
                    o += r ? ", {\n" : "{\n";
                    for (auto & blk : op->regions[r]) {
                        print_block(o, *blk, nv, na, indent + 2, true);
                    }
                    o += pad + "}";
                }
                o += ")";
            }
            if (!op->attrs.empty()) {
                o += " {" + op->attrs + "}";
            }
            o += " : " + tuple(ot, true) + " -> " + tuple(rt, false) + "\n";
        }
    }

    std::string print(Block & b, int indent) {
        names.assign(types.size(), "");
        std::string o;
        print_block(o, b, 0, 0, indent, true);
        return o;
    }
};

}  // namespace emit
