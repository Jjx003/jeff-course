#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

// ---------------------------------------------------------------------------
// TypeId / Column / Schema / Value / Tuple  (from module 09/10)
// ---------------------------------------------------------------------------

enum class TypeId { INT32, INT64, FLOAT64, VARCHAR };

static size_t TypeSize(TypeId t) {
    switch (t) { case TypeId::INT32: return 4; case TypeId::INT64: return 8;
                 case TypeId::FLOAT64: return 8; case TypeId::VARCHAR: return 4; }
    return 0;
}

struct Column { std::string name; TypeId type; size_t offset; size_t size; };

class Schema {
public:
    Schema(std::initializer_list<std::pair<std::string, TypeId>> cols) { Init(cols.begin(), cols.end()); }
    template<typename It>
    Schema(It b, It e) { Init(b, e); }
    const Column& GetColumn(size_t i) const { return columns_[i]; }
    size_t        NumColumns()         const { return columns_.size(); }
    size_t        TupleSize()          const { return tuple_size_; }
private:
    template<typename It>
    void Init(It b, It e) {
        size_t off = 0;
        for (auto it = b; it != e; ++it) {
            size_t sz = TypeSize(it->second);
            columns_.push_back({it->first, it->second, off, sz});
            off += sz;
        }
        tuple_size_ = off;
    }
    std::vector<Column> columns_;
    size_t              tuple_size_{0};
};

class Value {
public:
    explicit Value(int32_t v)     : type_(TypeId::INT32),   data_(v) {}
    explicit Value(int64_t v)     : type_(TypeId::INT64),   data_(v) {}
    explicit Value(double v)      : type_(TypeId::FLOAT64), data_(v) {}
    explicit Value(std::string v) : type_(TypeId::VARCHAR), data_(std::move(v)) {}
    TypeId      Type()     const { return type_; }
    std::string ToString() const {
        return std::visit([](auto&& v) -> std::string {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::string>) return v;
            else return std::to_string(v);
        }, data_);
    }
    int32_t     AsInt32()   const { return std::get<int32_t>(data_); }
    std::string AsVarchar() const { return std::get<std::string>(data_); }
private:
    TypeId type_;
    std::variant<int32_t, int64_t, double, std::string> data_;
};

class Tuple {
public:
    Tuple() = default;
    Tuple(const Schema& schema, std::initializer_list<Value> values) {
        data_.resize(schema.TupleSize());
        size_t i = 0;
        for (const Value& v : values) {
            const Column& col = schema.GetColumn(i++);
            switch (col.type) {
                case TypeId::INT32:   { int32_t x=v.AsInt32(); std::memcpy(data_.data()+col.offset,&x,4); break; }
                case TypeId::INT64:   break;
                case TypeId::FLOAT64: break;
                case TypeId::VARCHAR: {
                    uint32_t voff=static_cast<uint32_t>(data_.size()-schema.TupleSize());
                    std::memcpy(data_.data()+col.offset,&voff,4);
                    for(char c:v.AsVarchar()) data_.push_back(static_cast<std::byte>(c));
                    data_.push_back(std::byte{0}); break;
                }
            }
        }
    }
    Value GetValue(const Schema& schema, size_t col_idx) const {
        const Column& col = schema.GetColumn(col_idx);
        switch (col.type) {
            case TypeId::INT32:   { int32_t x; std::memcpy(&x,data_.data()+col.offset,4); return Value{x}; }
            case TypeId::INT64:   { int32_t x=0; return Value{x}; }
            case TypeId::FLOAT64: { int32_t x=0; return Value{x}; }
            case TypeId::VARCHAR: {
                uint32_t voff; std::memcpy(&voff,data_.data()+col.offset,4);
                const char* s=reinterpret_cast<const char*>(data_.data()+schema.TupleSize()+voff);
                return Value{std::string(s)};
            }
        }
        return Value{int32_t{0}};
    }
    std::vector<std::byte>& Data() { return data_; }
    const std::vector<std::byte>& Data() const { return data_; }
private:
    std::vector<std::byte> data_;
};

// Concatenate two tuples' raw bytes
static Tuple ConcatTuples(const Tuple& l, const Tuple& r) {
    Tuple result;
    auto& rd = const_cast<Tuple&>(r).Data();
    auto& ld = const_cast<Tuple&>(l).Data();
    result.Data().insert(result.Data().end(), ld.begin(), ld.end());
    result.Data().insert(result.Data().end(), rd.begin(), rd.end());
    return result;
}

// ---------------------------------------------------------------------------
// TableHeap / AbstractExecutor / SeqScanExecutor
// ---------------------------------------------------------------------------

class TableHeap {
public:
    explicit TableHeap(const Schema& s) : schema_(s) {}
    void InsertTuple(const Tuple& t) { tuples_.push_back(t); }
    size_t Size()                   const { return tuples_.size(); }
    const Tuple& GetTuple(size_t i) const { return tuples_[i]; }
    const Schema& GetSchema()        const { return schema_; }
private:
    const Schema& schema_;
    std::vector<Tuple> tuples_;
};

class AbstractExecutor {
public:
    virtual ~AbstractExecutor() = default;
    virtual void Init() = 0; virtual Tuple* Next() = 0; virtual void Close() = 0;
};

using Predicate = std::function<bool(const Tuple&, const Schema&)>;

class SeqScanExecutor : public AbstractExecutor {
public:
    SeqScanExecutor(TableHeap* t, const Schema& s, Predicate p = nullptr)
        : table_(t), schema_(s), pred_(std::move(p)) {}
    void Init()  override { idx_ = 0; }
    void Close() override {}
    Tuple* Next() override {
        while (idx_ < table_->Size()) {
            current_ = table_->GetTuple(idx_++);
            if (!pred_ || pred_(current_, schema_)) return &current_;
        }
        return nullptr;
    }
private:
    TableHeap* table_; const Schema& schema_; Predicate pred_;
    size_t idx_{0}; Tuple current_;
};

// ---------------------------------------------------------------------------
// NestedLoopJoinExecutor
// ---------------------------------------------------------------------------

class NestedLoopJoinExecutor : public AbstractExecutor {
public:
    NestedLoopJoinExecutor(AbstractExecutor* left, AbstractExecutor* right,
                           std::function<bool(const Tuple&, const Tuple&)> pred)
        : left_(left), right_(right), join_pred_(std::move(pred)) {}

    void Init() override {
        left_tuples_.clear();
        left_->Init();
        while (Tuple* t = left_->Next()) left_tuples_.push_back(*t);
        left_->Close();
        left_idx_ = 0;
        right_->Init();
        AdvanceRight();
    }

    Tuple* Next() override {
        while (left_idx_ < left_tuples_.size()) {
            while (has_right_) {
                Tuple r_copy = cur_right_;
                AdvanceRight();
                if (join_pred_(left_tuples_[left_idx_], r_copy)) {
                    current_ = ConcatTuples(left_tuples_[left_idx_], r_copy);
                    return &current_;
                }
            }
            ++left_idx_;
            right_->Init();
            AdvanceRight();
        }
        return nullptr;
    }

    void Close() override { right_->Close(); }

private:
    void AdvanceRight() {
        Tuple* r = right_->Next();
        if (r) { cur_right_ = *r; has_right_ = true; }
        else   { has_right_ = false; }
    }

    AbstractExecutor* left_;
    AbstractExecutor* right_;
    std::function<bool(const Tuple&, const Tuple&)> join_pred_;
    std::vector<Tuple> left_tuples_;
    size_t left_idx_{0};
    Tuple  cur_right_;
    bool   has_right_{false};
    Tuple  current_;
};

// ---------------------------------------------------------------------------
// HashJoinExecutor
// ---------------------------------------------------------------------------

class HashJoinExecutor : public AbstractExecutor {
public:
    HashJoinExecutor(AbstractExecutor* left, AbstractExecutor* right,
                     std::function<int32_t(const Tuple&)> left_key,
                     std::function<int32_t(const Tuple&)> right_key)
        : left_(left), right_(right),
          left_key_fn_(std::move(left_key)), right_key_fn_(std::move(right_key)) {}

    void Init() override {
        hash_table_.clear();
        left_->Init();
        while (Tuple* t = left_->Next()) {
            hash_table_[left_key_fn_(*t)].push_back(*t);
        }
        left_->Close();
        right_->Init();
        cur_bucket_ = nullptr;
        bucket_idx_ = 0;
    }

    Tuple* Next() override {
        while (true) {
            if (cur_bucket_ && bucket_idx_ < cur_bucket_->size()) {
                current_ = ConcatTuples((*cur_bucket_)[bucket_idx_++], cur_right_);
                return &current_;
            }
            Tuple* r = right_->Next();
            if (!r) return nullptr;
            cur_right_ = *r;
            int32_t key = right_key_fn_(cur_right_);
            auto it = hash_table_.find(key);
            if (it != hash_table_.end()) { cur_bucket_ = &it->second; bucket_idx_ = 0; }
            else cur_bucket_ = nullptr;
        }
    }

    void Close() override { right_->Close(); }

private:
    AbstractExecutor* left_;
    AbstractExecutor* right_;
    std::function<int32_t(const Tuple&)> left_key_fn_;
    std::function<int32_t(const Tuple&)> right_key_fn_;
    std::unordered_map<int32_t, std::vector<Tuple>> hash_table_;
    std::vector<Tuple>* cur_bucket_{nullptr};
    size_t              bucket_idx_{0};
    Tuple               cur_right_;
    Tuple               current_;
};

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

// Number of bytes a tuple of schema `s` occupies when it starts at `p`: the
// fixed region plus the variable section, which ends after the NUL of the
// VARCHAR stored furthest into it.
static size_t TupleBytes(const std::byte* p, const Schema& s) {
    size_t var_end = 0;
    for (size_t i = 0; i < s.NumColumns(); ++i) {
        const Column& col = s.GetColumn(i);
        if (col.type != TypeId::VARCHAR) continue;
        uint32_t voff;
        std::memcpy(&voff, p + col.offset, 4);
        const char* str = reinterpret_cast<const char*>(p + s.TupleSize() + voff);
        var_end = std::max(var_end, voff + std::strlen(str) + 1);
    }
    return s.TupleSize() + var_end;
}

// A joined tuple is the left tuple's bytes followed by the right tuple's
// bytes. The left variable section sits between the two fixed regions, so the
// right half starts at TupleBytes(left), not at ls.TupleSize().
static void PrintJoinRow(const Tuple& t, const Schema& ls, const Schema& rs) {
    const std::byte* p = t.Data().data();
    size_t split = TupleBytes(p, ls);
    Tuple left, right;
    left.Data().assign(p, p + split);
    right.Data().assign(p + split, p + t.Data().size());
    for (size_t i = 0; i < ls.NumColumns(); ++i) {
        if (i > 0) std::cout << " | ";
        std::cout << left.GetValue(ls, i).ToString();
    }
    for (size_t i = 0; i < rs.NumColumns(); ++i) {
        std::cout << " | " << right.GetValue(rs, i).ToString();
    }
    std::cout << "\n";
}

static void PrintJoin(AbstractExecutor& exec, const Schema& ls, const Schema& rs) {
    exec.Init();
    while (Tuple* t = exec.Next()) PrintJoinRow(*t, ls, rs);
    exec.Close();
}

int main() {
    Schema emp_schema{{"id", TypeId::INT32}, {"name", TypeId::VARCHAR}};
    Schema dept_schema{{"emp_id", TypeId::INT32}, {"dept", TypeId::VARCHAR}};

    TableHeap emp(emp_schema);
    emp.InsertTuple(Tuple(emp_schema,  {Value{int32_t{1}}, Value{std::string{"Alice"}}}));
    emp.InsertTuple(Tuple(emp_schema,  {Value{int32_t{2}}, Value{std::string{"Bob"}}}));
    emp.InsertTuple(Tuple(emp_schema,  {Value{int32_t{3}}, Value{std::string{"Carol"}}}));

    TableHeap dept(dept_schema);
    dept.InsertTuple(Tuple(dept_schema, {Value{int32_t{1}}, Value{std::string{"Eng"}}}));
    dept.InsertTuple(Tuple(dept_schema, {Value{int32_t{2}}, Value{std::string{"Mkt"}}}));
    dept.InsertTuple(Tuple(dept_schema, {Value{int32_t{2}}, Value{std::string{"Sales"}}}));

    auto emp_id  = [&](const Tuple& t) { return t.GetValue(emp_schema, 0).AsInt32(); };
    auto dept_id = [&](const Tuple& t) { return t.GetValue(dept_schema, 0).AsInt32(); };

    std::cout << "NestedLoopJoin (employees JOIN departments ON id=emp_id):\n";
    {
        SeqScanExecutor left_scan(&emp, emp_schema);
        SeqScanExecutor right_scan(&dept, dept_schema);
        NestedLoopJoinExecutor nlj(&left_scan, &right_scan,
            [&](const Tuple& l, const Tuple& r) { return emp_id(l) == dept_id(r); });
        PrintJoin(nlj, emp_schema, dept_schema);
    }

    std::cout << "\nHashJoin (employees JOIN departments ON id=emp_id):\n";
    {
        // Build on employees (left), probe with departments (right).
        SeqScanExecutor left_scan(&emp, emp_schema);
        SeqScanExecutor right_scan(&dept, dept_schema);
        HashJoinExecutor hj(&left_scan, &right_scan, emp_id, dept_id);
        PrintJoin(hj, emp_schema, dept_schema);
    }

    return 0;
}
