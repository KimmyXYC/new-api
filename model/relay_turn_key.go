package model

import (
	"crypto/hkdf"
	"crypto/rand"
	"crypto/sha256"
	"errors"

	"gorm.io/gorm"
	"gorm.io/gorm/clause"
)

// RelayTurnKey is private to the gateway. Never put it in the user DTO or cache.
type RelayTurnKey struct {
	UserID int    `gorm:"primaryKey;autoIncrement:false" json:"-"`
	Secret []byte `gorm:"not null" json:"-"`
}

// RelayTurnSigningKey returns only the domain-specific subkey.
func RelayTurnSigningKey(userID int) ([]byte, error) {
	if userID <= 0 || DB == nil {
		return nil, errors.New("missing relay user")
	}
	var row RelayTurnKey
	err := DB.Where("user_id = ?", userID).Take(&row).Error
	if errors.Is(err, gorm.ErrRecordNotFound) {
		err = DB.Transaction(func(tx *gorm.DB) error {
			// Serialize provisioning with permanent account deletion.
			if err := lockForUpdate(tx).Select("id").First(&User{}, userID).Error; err != nil {
				return err
			}
			candidate := RelayTurnKey{UserID: userID, Secret: make([]byte, 32)}
			rand.Read(candidate.Secret)
			if err := tx.Clauses(clause.OnConflict{DoNothing: true}).Create(&candidate).Error; err != nil {
				return err
			}
			return tx.Where("user_id = ?", userID).Take(&row).Error
		})
	}
	if err != nil {
		return nil, err
	}
	if len(row.Secret) != 32 {
		return nil, errors.New("invalid relay signing secret")
	}
	return hkdf.Key(sha256.New, row.Secret, []byte("new-api:server-secret:v1"), "new-api:server-secret:subkey:v1:sidecar", 32)
}
