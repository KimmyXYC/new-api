package gemini

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/internal/convdiag"
	kitutil "github.com/QuantumNous/new-api/relaykit/relayconvert/kitutil"
	"github.com/QuantumNous/new-api/relaykit/types"
)

var geminiOpenAPISchemaAllowedFields = map[string]struct{}{
	"anyOf":            {},
	"default":          {},
	"description":      {},
	"enum":             {},
	"example":          {},
	"format":           {},
	"items":            {},
	"maxItems":         {},
	"maxLength":        {},
	"maxProperties":    {},
	"maximum":          {},
	"minItems":         {},
	"minLength":        {},
	"minProperties":    {},
	"minimum":          {},
	"nullable":         {},
	"pattern":          {},
	"properties":       {},
	"propertyOrdering": {},
	"required":         {},
	"title":            {},
	"type":             {},
}

const geminiFunctionSchemaMaxDepth = 64

func CleanFunctionParameters(params interface{}) interface{} {
	return cleanGeminiFunctionParametersWithDepth(params, 0)
}

// CleanFunctionParametersJSON is CleanFunctionParameters for raw function
// parameters. Parameters with an empty properties object are left out.
func CleanFunctionParametersJSON(parameters json.RawMessage) (json.RawMessage, error) {
	if len(parameters) == 0 {
		return nil, nil
	}
	var schema any
	if err := kitutil.Unmarshal(parameters, &schema); err != nil {
		return nil, err
	}
	if object, ok := schema.(map[string]any); ok {
		if properties, ok := object["properties"].(map[string]any); ok && len(properties) == 0 {
			return nil, nil
		}
	}
	cleaned := CleanFunctionParameters(schema)
	if cleaned == nil {
		return nil, nil
	}
	return kitutil.Marshal(cleaned)
}

func cleanGeminiFunctionParametersWithDepth(params interface{}, depth int) interface{} {
	if params == nil {
		return nil
	}

	if depth >= geminiFunctionSchemaMaxDepth {
		return cleanGeminiFunctionParametersShallow(params)
	}

	switch v := params.(type) {
	case map[string]interface{}:
		cleanedMap := make(map[string]interface{}, len(v))
		for key, val := range v {
			if _, ok := geminiOpenAPISchemaAllowedFields[key]; ok {
				cleanedMap[key] = val
			}
		}

		normalizeGeminiSchemaTypeAndNullable(cleanedMap)
		sanitizeGeminiEnum(cleanedMap)
		sanitizeGeminiFormat(cleanedMap)

		if props, ok := cleanedMap["properties"].(map[string]interface{}); ok && props != nil {
			cleanedProps := make(map[string]interface{}, len(props))
			for propName, propValue := range props {
				cleanedProps[propName] = cleanGeminiFunctionParametersWithDepth(propValue, depth+1)
			}
			if len(cleanedProps) == 0 && depth > 0 {
				delete(cleanedMap, "properties")
			} else {
				cleanedMap["properties"] = cleanedProps
			}
		}

		if items, ok := cleanedMap["items"].(map[string]interface{}); ok && items != nil {
			cleanedMap["items"] = cleanGeminiFunctionParametersWithDepth(items, depth+1)
		}
		if itemsArray, ok := cleanedMap["items"].([]interface{}); ok && len(itemsArray) > 0 {
			cleanedMap["items"] = cleanGeminiFunctionParametersWithDepth(itemsArray[0], depth+1)
		}

		if nested, ok := cleanedMap["anyOf"].([]interface{}); ok && nested != nil {
			cleanGeminiAnyOf(cleanedMap, nested, depth)
		}

		ensureGeminiSchemaConstraints(cleanedMap)

		return cleanedMap
	case []interface{}:
		cleanedArray := make([]interface{}, len(v))
		for i, item := range v {
			cleanedArray[i] = cleanGeminiFunctionParametersWithDepth(item, depth+1)
		}
		return cleanedArray
	default:
		return params
	}
}

func cleanGeminiFunctionParametersShallow(params interface{}) interface{} {
	switch v := params.(type) {
	case map[string]interface{}:
		cleanedMap := make(map[string]interface{}, len(v))
		for key, val := range v {
			if _, ok := geminiOpenAPISchemaAllowedFields[key]; ok {
				cleanedMap[key] = val
			}
		}
		normalizeGeminiSchemaTypeAndNullable(cleanedMap)
		sanitizeGeminiEnum(cleanedMap)
		sanitizeGeminiFormat(cleanedMap)
		delete(cleanedMap, "properties")
		delete(cleanedMap, "items")
		delete(cleanedMap, "anyOf")
		ensureGeminiSchemaConstraints(cleanedMap)
		return cleanedMap
	case []interface{}:
		return []interface{}{}
	default:
		return params
	}
}

// sanitizeGeminiEnum keeps the enum constraint only when every element is a
// string and the schema type is STRING (or untyped, which defaults to STRING),
// the only form Gemini's legacy Schema accepts. Any other shape is dropped
// (e.g. empty enums, boolean or number elements, which valid JSON Schema allows
// but Gemini rejects with a 400). This widens the value domain for that schema,
// a deliberate lossy relaxation: the declared type is preserved, string enums
// pass through untouched.
func sanitizeGeminiEnum(schema map[string]interface{}) {
	raw, exists := schema["enum"]
	if !exists {
		return
	}
	if typeName, ok := schema["type"].(string); ok && typeName != "" && typeName != "STRING" {
		delete(schema, "enum")
		return
	}
	values, ok := raw.([]interface{})
	if !ok || len(values) == 0 {
		delete(schema, "enum")
		return
	}
	for _, value := range values {
		if _, isString := value.(string); !isString {
			delete(schema, "enum")
			return
		}
	}
}

func isValidGeminiOpenAPIFormat(typeName string, format string) bool {
	switch strings.ToUpper(strings.TrimSpace(typeName)) {
	case "STRING":
		return format == "enum" || format == "date-time"
	case "INTEGER":
		return format == "int32" || format == "int64"
	case "NUMBER":
		return format == "float" || format == "double"
	default:
		return false
	}
}

func sanitizeGeminiFormat(schema map[string]interface{}) {
	raw, exists := schema["format"]
	if !exists {
		return
	}
	format, ok := raw.(string)
	typeName, _ := schema["type"].(string)
	if !ok || !isValidGeminiOpenAPIFormat(typeName, format) {
		delete(schema, "format")
	}
}

func isPureNullGeminiBranch(item any) bool {
	m, ok := item.(map[string]any)
	if !ok {
		return false
	}
	if _, hasType := m["type"]; hasType {
		return false
	}
	if _, hasAnyOf := m["anyOf"]; hasAnyOf {
		return false
	}
	nullable, _ := m["nullable"].(bool)
	return nullable
}

func cleanGeminiAnyOf(cleanedMap map[string]any, nested []any, depth int) {
	hasNull := false
	nonNull := make([]any, 0, len(nested))
	for _, item := range nested {
		if rawMap, ok := item.(map[string]any); ok {
			if rawType, ok := rawMap["type"].(string); ok && strings.EqualFold(strings.TrimSpace(rawType), "null") {
				hasNull = true
				continue
			}
		}
		cleaned := cleanGeminiFunctionParametersWithDepth(item, depth+1)
		if isPureNullGeminiBranch(cleaned) {
			hasNull = true
			continue
		}
		nonNull = append(nonNull, cleaned)
	}
	if hasNull {
		cleanedMap["nullable"] = true
	}
	switch len(nonNull) {
	case 0:
		delete(cleanedMap, "anyOf")
	case 1:
		if single, ok := nonNull[0].(map[string]any); ok && hasNull {
			delete(cleanedMap, "anyOf")
			for key, val := range single {
				cleanedMap[key] = val
			}
			cleanedMap["nullable"] = true
			return
		}
		cleanedMap["anyOf"] = nonNull
	default:
		cleanedMap["anyOf"] = nonNull
	}
}

func ensureGeminiSchemaConstraints(schema map[string]any) {
	if _, hasAnyOf := schema["anyOf"]; !hasAnyOf {
		if _, hasType := schema["type"]; !hasType {
			switch {
			case schema["properties"] != nil:
				schema["type"] = "OBJECT"
			case schema["items"] != nil:
				schema["type"] = "ARRAY"
			default:
				schema["type"] = "STRING"
			}
		}
	}
	if schema["type"] == "ARRAY" {
		if _, hasItems := schema["items"]; !hasItems {
			schema["items"] = map[string]any{"type": "STRING"}
		}
	}
}

func normalizeGeminiSchemaTypeAndNullable(schema map[string]interface{}) {
	rawType, ok := schema["type"]
	if !ok || rawType == nil {
		return
	}

	normalize := func(t string) (string, bool) {
		switch strings.ToLower(strings.TrimSpace(t)) {
		case "object":
			return "OBJECT", false
		case "array":
			return "ARRAY", false
		case "string":
			return "STRING", false
		case "integer":
			return "INTEGER", false
		case "number":
			return "NUMBER", false
		case "boolean":
			return "BOOLEAN", false
		case "null":
			return "", true
		default:
			return t, false
		}
	}

	switch typed := rawType.(type) {
	case string:
		normalized, isNull := normalize(typed)
		if isNull {
			schema["nullable"] = true
			delete(schema, "type")
			return
		}
		schema["type"] = normalized
	case []interface{}:
		nullable := false
		var chosen string
		for _, item := range typed {
			if value, ok := item.(string); ok {
				normalized, isNull := normalize(value)
				if isNull {
					nullable = true
					continue
				}
				if chosen == "" {
					chosen = normalized
				}
			}
		}
		if nullable {
			schema["nullable"] = true
		}
		if chosen != "" {
			schema["type"] = chosen
		} else {
			delete(schema, "type")
		}
	}
}

// FunctionParameters returns the Gemini function declaration field that
// carries schema, and its value. When jsonSchema is true (Vertex AI and
// Gemini v1beta), the schema goes directly to parametersJsonSchema unchanged,
// matching standard JSON Schema semantics without OpenAPI lossy rewriting.
// Otherwise (Gemini v1), it is cleaned for Gemini's typed Schema, left out
// when its properties are empty, and misfits names what the typed Schema
// cannot carry.
func FunctionParameters(schema any, jsonSchema bool) (field string, value any, misfits []string) {
	if jsonSchema {
		return "parametersJsonSchema", schema, nil
	}
	misfits = schemaMisfits(schema)
	object, _ := schema.(map[string]any)
	properties, hasProperties := object["properties"].(map[string]any)
	emptyObject := hasProperties && len(properties) == 0
	if emptyObject {
		for key, item := range object {
			switch key {
			case "type", "properties":
				continue
			case "required":
				if required, _ := item.([]any); len(required) == 0 {
					continue
				}
			}
			if _, allowed := geminiOpenAPISchemaAllowedFields[key]; allowed {
				misfits = append(misfits, "constraints on an empty object")
				break
			}
		}
		return "parameters", nil, misfits
	}
	return "parameters", CleanFunctionParameters(schema), misfits
}

// ApplyResponseSchema sets the structured output schema from the json_schema
// object of an OpenAI response format. When jsonSchema is true (Vertex AI and
// Gemini v1beta), the schema is sent unchanged as responseJsonSchema. Otherwise
// it keeps the responseSchema cleanup and records any dropped JSON Schema
// features as diagnostics.
func ApplyResponseSchema(ctx context.Context, config *dto.GeminiChatGenerationConfig, rawFormat json.RawMessage, path string, jsonSchema bool) {
	var format dto.FormatJsonSchema
	if err := kitutil.Unmarshal(rawFormat, &format); err != nil {
		return
	}
	if jsonSchema {
		// The raw member keeps the client's key order.
		var raw struct {
			Schema json.RawMessage `json:"schema"`
		}
		if err := kitutil.Unmarshal(rawFormat, &raw); err == nil && len(raw.Schema) > 0 && string(raw.Schema) != "null" {
			config.ResponseJsonSchema = raw.Schema
			return
		}
	}
	misfits := schemaMisfits(format.Schema)
	config.ResponseSchema = RemoveAdditionalProperties(format.Schema, 0)
	if len(misfits) > 0 {
		convdiag.Add(ctx, types.ConversionDiagnostic{
			Code:     "gemini_schema_keyword_dropped",
			Path:     path,
			Message:  fmt.Sprintf("Gemini response schema cannot carry %s", strings.Join(misfits, ", ")),
			Severity: types.ConversionDiagnosticWarning,
		})
	}
}

// schemaMisfits lists what Gemini's typed Schema cannot hold of a JSON Schema
// as written: keywords outside its fields, type arrays, non-string enum
// values, tuple items, boolean schemas, and nesting deeper than
// CleanFunctionParameters keeps. additionalProperties and $schema are not
// misfits: agent tools and OpenAI strict schemas carry them on nearly every
// object, and dropping them as before keeps those requests unchanged for
// upstreams that do not pass the JSON Schema fields through.
func schemaMisfits(schema any) []string {
	found := make(map[string]struct{})
	collectSchemaMisfits(schema, 0, found)
	misfits := make([]string, 0, len(found))
	for misfit := range found {
		misfits = append(misfits, misfit)
	}
	slices.Sort(misfits)
	return misfits
}

func collectSchemaMisfits(schema any, depth int, found map[string]struct{}) {
	if depth > geminiFunctionSchemaMaxDepth {
		found[fmt.Sprintf("nesting deeper than %d levels", geminiFunctionSchemaMaxDepth)] = struct{}{}
		return
	}
	value, ok := schema.(map[string]any)
	if !ok {
		if _, isBool := schema.(bool); isBool {
			found["boolean schemas"] = struct{}{}
		}
		return
	}
	var normalizedType string
	hasType := false
	hasAnyOf := false
	for key, item := range value {
		if _, allowed := geminiOpenAPISchemaAllowedFields[key]; !allowed {
			if key == "$schema" {
				continue
			}
			if key == "additionalProperties" {
				if _, isBool := item.(bool); isBool {
					continue
				}
			}
			found[key] = struct{}{}
			continue
		}
		switch key {
		case "type":
			hasType = true
			switch typed := item.(type) {
			case []any:
				found["type arrays"] = struct{}{}
			case string:
				t := strings.ToLower(strings.TrimSpace(typed))
				normalizedType = t
				switch t {
				case "object", "array", "string", "integer", "number", "boolean":
				case "null":
					found["null type"] = struct{}{}
				default:
					found["unsupported type"] = struct{}{}
				}
			default:
				found["unsupported type"] = struct{}{}
			}
		case "enum":
			values, isArray := item.([]any)
			if !isArray || len(values) == 0 {
				found["empty enum"] = struct{}{}
				continue
			}
			if slices.ContainsFunc(values, func(value any) bool {
				_, isString := value.(string)
				return !isString
			}) {
				found["non-string enum values"] = struct{}{}
			}
		case "properties":
			properties, _ := item.(map[string]any)
			if depth > 0 && len(properties) == 0 {
				found["empty object properties"] = struct{}{}
			}
			for _, property := range properties {
				collectSchemaMisfits(property, depth+1, found)
			}
		case "items":
			entries, isTuple := item.([]any)
			if !isTuple {
				collectSchemaMisfits(item, depth+1, found)
				continue
			}
			found["tuple items"] = struct{}{}
			for _, entry := range entries {
				collectSchemaMisfits(entry, depth+1, found)
			}
		case "anyOf":
			hasAnyOf = true
			variants, isArray := item.([]any)
			if !isArray || len(variants) == 0 {
				found["empty anyOf"] = struct{}{}
				continue
			}
			for _, variant := range variants {
				collectSchemaMisfits(variant, depth+1, found)
			}
		}
	}
	if !hasType && !hasAnyOf {
		found["missing type"] = struct{}{}
	}
	if normalizedType == "array" {
		if items, exists := value["items"]; !exists || items == nil {
			found["array without items"] = struct{}{}
		}
	}
	if rawFormat, exists := value["format"]; exists {
		format, isString := rawFormat.(string)
		if !isString || !isValidGeminiOpenAPIFormat(normalizedType, format) {
			found["unsupported format"] = struct{}{}
		}
	}
	if _, hasEnum := value["enum"]; hasEnum && normalizedType != "" && normalizedType != "string" {
		found["non-string enum type"] = struct{}{}
	}
}

func RemoveAdditionalProperties(schema interface{}, depth int) interface{} {
	if depth >= 5 {
		return schema
	}

	value, ok := schema.(map[string]interface{})
	if !ok || len(value) == 0 {
		return schema
	}
	delete(value, "title")
	delete(value, "$schema")
	if typeVal, exists := value["type"]; !exists || (typeVal != "object" && typeVal != "array") {
		return schema
	}
	switch value["type"] {
	case "object":
		delete(value, "additionalProperties")
		if properties, ok := value["properties"].(map[string]interface{}); ok {
			for key, nested := range properties {
				properties[key] = RemoveAdditionalProperties(nested, depth+1)
			}
		}
		for _, field := range []string{"allOf", "anyOf", "oneOf"} {
			if nested, ok := value[field].([]interface{}); ok {
				for i, item := range nested {
					nested[i] = RemoveAdditionalProperties(item, depth+1)
				}
			}
		}
	case "array":
		if items, ok := value["items"].(map[string]interface{}); ok {
			value["items"] = RemoveAdditionalProperties(items, depth+1)
		}
	}

	return value
}

func OpenAIToolChoiceToConfig(toolChoice any) *dto.ToolConfig {
	if toolChoice == nil {
		return nil
	}

	if toolChoiceStr, ok := toolChoice.(string); ok {
		config := &dto.ToolConfig{
			FunctionCallingConfig: &dto.FunctionCallingConfig{},
		}
		switch toolChoiceStr {
		case "auto":
			config.FunctionCallingConfig.Mode = "AUTO"
		case "none":
			config.FunctionCallingConfig.Mode = "NONE"
		case "required":
			config.FunctionCallingConfig.Mode = "ANY"
		default:
			config.FunctionCallingConfig.Mode = "AUTO"
		}
		return config
	}

	if toolChoiceMap, ok := toolChoice.(map[string]interface{}); ok {
		if toolChoiceMap["type"] == "function" {
			config := &dto.ToolConfig{
				FunctionCallingConfig: &dto.FunctionCallingConfig{
					Mode: "ANY",
				},
			}
			if function, ok := toolChoiceMap["function"].(map[string]interface{}); ok {
				if name, ok := function["name"].(string); ok && name != "" {
					config.FunctionCallingConfig.AllowedFunctionNames = []string{name}
				}
			}
			return config
		}
		return nil
	}

	return nil
}

// geminiSchemaInt64Fields are Gemini Schema bounds typed int64, which the
// proto JSON encoding may send as strings.
var geminiSchemaInt64Fields = map[string]struct{}{
	"maxItems":      {},
	"minItems":      {},
	"maxLength":     {},
	"minLength":     {},
	"maxProperties": {},
	"minProperties": {},
}

// OpenAPISchemaToJSONSchema rewrites a schema in Gemini's OpenAPI subset as
// JSON Schema: type names are lowercased, nullable becomes a "null" type,
// example becomes examples, and int64 bounds sent as strings become numbers.
// It also returns the Gemini-only keywords JSON Schema cannot express, which
// are dropped (propertyOrdering).
func OpenAPISchemaToJSONSchema(schema any) (any, []string) {
	dropped := make(map[string]struct{})
	converted := openAPISchemaToJSONSchema(schema, 0, dropped)
	keywords := make([]string, 0, len(dropped))
	for keyword := range dropped {
		keywords = append(keywords, keyword)
	}
	slices.Sort(keywords)
	return converted, keywords
}

func openAPISchemaToJSONSchema(schema any, depth int, dropped map[string]struct{}) any {
	value, ok := schema.(map[string]any)
	if !ok || depth >= geminiFunctionSchemaMaxDepth {
		return schema
	}
	converted := make(map[string]any, len(value))
	nullable := false
	for key, item := range value {
		switch key {
		case "type":
			typeName, isString := item.(string)
			if !isString {
				converted[key] = item
				continue
			}
			typeName = strings.ToLower(strings.TrimSpace(typeName))
			if typeName != "" && typeName != "type_unspecified" {
				converted[key] = typeName
			}
		case "nullable":
			nullable, _ = item.(bool)
		case "propertyOrdering":
			dropped[key] = struct{}{}
		case "example":
			if _, exists := value["examples"]; exists {
				dropped[key] = struct{}{}
				continue
			}
			converted["examples"] = []any{item}
		case "properties":
			properties, isMap := item.(map[string]any)
			if !isMap {
				converted[key] = item
				continue
			}
			convertedProperties := make(map[string]any, len(properties))
			for name, property := range properties {
				convertedProperties[name] = openAPISchemaToJSONSchema(property, depth+1, dropped)
			}
			converted[key] = convertedProperties
		case "items":
			converted[key] = openAPISchemaToJSONSchema(item, depth+1, dropped)
		case "anyOf":
			variants, isArray := item.([]any)
			if !isArray {
				converted[key] = item
				continue
			}
			convertedVariants := make([]any, len(variants))
			for index, variant := range variants {
				convertedVariants[index] = openAPISchemaToJSONSchema(variant, depth+1, dropped)
			}
			converted[key] = convertedVariants
		default:
			if _, isInt64 := geminiSchemaInt64Fields[key]; isInt64 {
				if text, isString := item.(string); isString {
					if number, err := strconv.ParseInt(strings.TrimSpace(text), 10, 64); err == nil {
						converted[key] = number
						continue
					}
				}
			}
			converted[key] = item
		}
	}
	if !nullable {
		return converted
	}
	switch typed := converted["type"].(type) {
	case string:
		converted["type"] = []any{typed, "null"}
	default:
		if variants, isArray := converted["anyOf"].([]any); isArray {
			converted["anyOf"] = append(variants, map[string]any{"type": "null"})
		}
	}
	if values, isArray := converted["enum"].([]any); isArray && !slices.Contains(values, nil) {
		converted["enum"] = append(values, nil)
	}
	return converted
}
